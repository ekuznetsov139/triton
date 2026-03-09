/*
 * Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "../PatternTritonGPUOpToLLVM.h"
#include "TritonAMDGPUTransforms/WmmaGroup.h"
#include "Utility.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::triton::AMD {
namespace {

using ::mlir::triton::gpu::AMDWmmaEncodingAttr;
using ::mlir::triton::gpu::DotOperandEncodingAttr;
using ::mlir::triton::gpu::LinearEncodingAttr;

using ValueTable = std::map<std::tuple<unsigned, unsigned, unsigned>, Value>;

ValueTable getValuesFromDotOperandLayoutStruct(
    ConversionPatternRewriter &rewriter, const LLVMTypeConverter *typeConverter,
    int wmmaVer, Value value, int batch, int n0, int n1, int kBase,
    int kPadding, Type type, Location loc, int inv_scale=0) {
  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  auto elems = unpackLLElements(loc, value, rewriter);
  ValueTable vals;
  for (int b = 0; b < batch; b++) {
    for (int i = 0; i < n0; i++) {
      for (int j = 0; j < n1; j++) {
        Type elemTy = typeConverter->convertType(type);
        Type ty = vec_ty(elemTy, kBase);
        Value rawElems = tb.undef(ty);

        for (int k = 0; k < kBase; ++k) {
          int idx = (n0 * n1 * kBase * b + kBase * (n1 * i + j) + k) >> inv_scale;
          if (k < kBase - kPadding && idx<elems.size()) {

            rawElems =
                tb.insert_element(ty, rawElems, elems[idx], tb.i32_val(k));
          } else {
            // pad with zeros
            Value zero = LLVM::ConstantOp::create(rewriter, loc, elemTy,
                                                  rewriter.getZeroAttr(elemTy));
            rawElems = tb.insert_element(ty, rawElems, zero, tb.i32_val(k));
          }
        }

        Value convertedElems;
        if (type.isF32() || type.isF16()) {
          convertedElems = rawElems;
        } else if (type.isBF16()) {
          convertedElems = rawElems;
          // Before wmma v3, bf16 is converted to i16
          if (wmmaVer < 3)
            convertedElems = tb.bitcast(rawElems, vec_ty(i16_ty, kBase));
        } else {
          // Generalize: ceil bits to u32(s)
          unsigned bitWidth = kBase * type.getIntOrFloatBitWidth();
          unsigned numU32s = (bitWidth + 31) / 32;
          Type i32Ty = rewriter.getI32Type();  // i32_ty
          
          if (numU32s == 1) {
            Type srcTy = typeConverter->convertType(type);
            Value firstElem = tb.extract_element(srcTy, rawElems, tb.i32_val(0));
            convertedElems = rewriter.create<LLVM::ZExtOp>(loc, i32Ty, firstElem);
          } else {
            // Multi: bitcast as before
            convertedElems = tb.bitcast(rawElems, vec_ty(i32Ty, numU32s));
          }
        } 
        vals[{b, i, j}] = convertedElems;
      }
    }
  }
  return vals;
}

Value struct_to_u32(TritonLLVMOpBuilder &tb, ConversionPatternRewriter &rewriter, Location loc, Value struct_val, int base, int num) {
  Value b0 = rewriter.create<LLVM::ExtractValueOp>(loc, i8_ty, struct_val, ArrayRef<long>{base+0});
  Value b1 = rewriter.create<LLVM::ExtractValueOp>(loc, i8_ty, struct_val, ArrayRef<long>{base+1});
  Value b2 = rewriter.create<LLVM::ExtractValueOp>(loc, i8_ty, struct_val, ArrayRef<long>{base+2});
  Value b3 = rewriter.create<LLVM::ExtractValueOp>(loc, i8_ty, struct_val, ArrayRef<long>{base+3});

  Value r0 = tb.zext(i32_ty, b0);
  Value r1 = tb.shl(tb.zext(i32_ty, b1), tb.i32_val(8));
  Value r2 = tb.shl(tb.zext(i32_ty, b2), tb.i32_val(16));
  Value r3 = tb.shl(tb.zext(i32_ty, b3), tb.i32_val(24));
  return tb.or_(tb.or_(r0, r1), tb.or_(r2, r3));
}

// 'value': vector of 4 u8's
// batch=1 n0=1 n1=8 kBase=1
// Each thread fetches 8 'value's either from lanes 0..7 (if it is below 16) or from lanes 8..15 (if it is above 1),
// and returns a matrix of [batch, n0, 8] u8's

ValueTable getValuesFromDotOperandLayoutStruct_ScaleShuffle(
    ConversionPatternRewriter &rewriter, const LLVMTypeConverter *typeConverter,
    int wmmaVer, Value value, int batch, int n0, int n1, int kBase,
    int kPadding, Type type, Location loc) {
  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  ValueTable vals;

  Value lane_id = rewriter.create<LLVM::AndOp>(loc, rewriter.create<ROCDL::ThreadIdXOp>(loc, i32_ty), tb.i32_val(16));
  lane_id = tb.lshr(lane_id, tb.i32_val(1));
  for (int b = 0; b < batch; b++) 
  {
    for (int i = 0; i < n0; i++) 
    {
      auto slice = struct_to_u32(tb, rewriter, loc, value, (n0 * n1 * b + n1 * i)>>1, 4);

      for (int k=0; k<8; k++) {
        vals[{b, i, k}] = mlir::LLVM::AMD::shuffleIdx(loc, rewriter, slice, tb.add(tb.i32_val(k), lane_id), ISAFamily::RDNA4);
//        vals[{b, i, k}] = slice;
      }
    }
  }
  return vals;
}



static inline int32_t getWmmaF8F6F4MatrixFormat(Type t) {
  return llvm::TypeSwitch<Type, int32_t>(t)
      .Case<Float8E4M3FNType>([](Type) { return 0; })
      .Case<Float8E5M2Type>([](Type) { return 1; })
      .Case<Float6E2M3FNType>([](Type) { return 2; })
      .Case<Float6E3M2FNType>([](Type) { return 3; })
      .Case<Float4E2M1FNType>([](Type) { return 4; })
      .Default([](Type) { return -1; });
}

Value generateWMMAIntrinsic(ConversionPatternRewriter &rewriter, Location loc,
                            int wmmaVer, Value valA, Value valB, Value valC,
                            Type aElType, Type bElType, Type dElType,
                            StringRef name, std::optional<bool> tiedLower) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  LLVM::FastmathFlagsAttr defaultFlags{};
  SmallVector<Value> operands;

  if (wmmaVer == 1 || wmmaVer == 2) {
    // arguments for v1 and v2:
    // int:   %A_sign, %A, %B_sign, %B, %C, [%clamp]
    // float: %A, %B, %C, [%tied_to_high]
    if (aElType.isInteger())
      operands.push_back(b.int_val(1, !aElType.isUnsignedInteger()));
    operands.push_back(valA);

    if (bElType.isInteger())
      operands.push_back(b.int_val(1, !bElType.isUnsignedInteger()));
    operands.push_back(valB);

    operands.push_back(valC);

    if (tiedLower.has_value() || 32 / dElType.getIntOrFloatBitWidth() > 1 ||
        dElType.isInteger(32))
      operands.push_back(b.int_val(1, tiedLower.value_or(false)));
  } else {
    assert(wmmaVer == 3 && "unexpected wmma version");
    // arguments for v3:
    // int:          %A_mod, %A, %B_mod, %B, %C, %A_reuse, %B_reuse
    // f32/f16/bf16: %A_mod, %A, %B_mod, %B, %C_mod, %C, %A_reuse, %B_reuse
    // f8/bf8:       %A, %B, %C_mod, %C, %A_reuse, %B_reuse
    if (aElType.isInteger())
      operands.push_back(b.int_val(1, !aElType.isUnsignedInteger()));
    else if (aElType.isFloat(16) || aElType.isF32())
      operands.push_back(b.int_val(1, 0));
    operands.push_back(valA);

    if (bElType.isInteger())
      operands.push_back(b.int_val(1, !bElType.isUnsignedInteger()));
    else if (bElType.isFloat(16) || bElType.isF32())
      operands.push_back(b.int_val(1, 0));
    operands.push_back(valB);

    if (bElType.isFloat(16) || bElType.isF32() || aElType.isFloat(8))
      operands.push_back(b.int_val(16, 0));
    operands.push_back(valC);

    operands.push_back(b.i1_val(0));
    operands.push_back(b.i1_val(0));
  }

  auto wmmaIntrinsic = LLVM::createLLVMIntrinsicCallOp(
      rewriter, loc, name, valC.getType(), operands);
  return wmmaIntrinsic.getResult(0);
}

Value generateScaledWMMAIntrinsic(ConversionPatternRewriter &rewriter,
                                  Location loc, Value valA, Value valScaleA,
                                  Value valB, Value valScaleB, Value valC,
                                  Type aElType, Type bElType, Type dElType,
                                  int scaleKWidth, int opSelScaleA,
                                  int opSelScaleB, int wmmaVer) {
  assert(scaleKWidth == 4 || scaleKWidth == 8);
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  std::string name = "llvm.amdgcn.wmma.scale";
  if (scaleKWidth == 8) {
    name += "16";
  }
  name += ".f32.16x16x128.f8f6f4";

  LLVM::FastmathFlagsAttr defaultFlags{};
  SmallVector<Value> operands;

  // Reference: llvm/include/llvm/IR/IntrinsicsAMDGPU.td,
  // int_amdgcn_wmma_scale_f32_16x16x128_f8f6f4
  Value fmtA = b.i32_val(getWmmaF8F6F4MatrixFormat(aElType));
  operands.push_back(fmtA);
  operands.push_back(valA);
  Value fmtB = b.i32_val(getWmmaF8F6F4MatrixFormat(bElType));
  operands.push_back(fmtB);
  operands.push_back(valB);
  // C_mod is unused. Should be set to 0
  Value modC = b.i16_val(0);
  operands.push_back(modC);
  operands.push_back(valC);
  // Set scale_opsel bit. 0: Use scales in 0..15 lanes; 1: Use scales in 16..31
  // lanes
  operands.push_back(b.i32_val(opSelScaleA));
  // Set a_scale_fmt to 0 = E8M0
  operands.push_back(b.i32_val(0));
  operands.push_back(valScaleA);
  // Set scale_opsel bit.
  operands.push_back(b.i32_val(opSelScaleB));
  // Set b_scale fmt to 0 = E8M0
  operands.push_back(b.i32_val(0));
  operands.push_back(valScaleB);
  // Set "Reuse matrix A" and "Reuse matrix B" to 0.
  operands.push_back(b.i1_val(0));
  operands.push_back(b.i1_val(0));
  auto wmmaIntrinsic = LLVM::createLLVMIntrinsicCallOp(
      rewriter, loc, name, valC.getType(), operands);
  return wmmaIntrinsic.getResult(0);
}

Value generateWMMAOp(ConversionPatternRewriter &rewriter, Location loc,
                     int version, Value valA, Value valB, Value valC,
                     Type aElType, Type bElType, Type dElType,
                     StringRef intrinsicName, std::optional<bool> tiedLower) {
  // Independent of wmma version because builtin functions are backward
  // compatible
  return generateWMMAIntrinsic(rewriter, loc, version, valA, valB, valC,
                               aElType, bElType, dElType, intrinsicName,
                               tiedLower);
}

// Conduct the Dot conversion.
LogicalResult convertDot(DotOp op, DotOpAdaptor adaptor,
                         ConversionPatternRewriter &rewriter,
                         const LLVMTypeConverter *typeConverter) {
  auto wmmaLayout = cast<AMDWmmaEncodingAttr>(
      cast<RankedTensorType>(op.getResult().getType()).getEncoding());
  int wmmaVer = wmmaLayout.getVersion();
  auto warpsPerCTA = wmmaLayout.getWarpsPerCTA();
  auto mnkDim = wmmaLayout.getInstrShape();

  auto loc = op.getLoc();
  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  Value a = op.getA();
  Value b = op.getB();
  Value d = op.getD();
  auto aTensorTy = cast<RankedTensorType>(a.getType());
  auto bTensorTy = cast<RankedTensorType>(b.getType());
  auto dTensorTy = cast<RankedTensorType>(d.getType());
  auto aElemTy = aTensorTy.getElementType();
  auto bElemTy = bTensorTy.getElementType();
  auto dElemTy = dTensorTy.getElementType();

  const auto kDimOperandSize = aTensorTy.getShape().back();

  std::string intrinsicName;
  FailureOr<WmmaIntrinsic> maybeWmmaIntrinsic =
      wmmaLayout.getIsTransposed()
          ? WmmaIntrinsic::get(wmmaVer, mnkDim[1], mnkDim[0], mnkDim[2],
                               bElemTy, aElemTy, dElemTy)
          : WmmaIntrinsic::get(wmmaVer, mnkDim[0], mnkDim[1], mnkDim[2],
                               aElemTy, bElemTy, dElemTy);
  if (failed(maybeWmmaIntrinsic)) {
    return op.emitError(
        "no matching matrix core intrinsic due to unsupported element type");
  }

  unsigned kDim = maybeWmmaIntrinsic->kDim;

  auto aEncoding = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
  auto bEncoding = cast<DotOperandEncodingAttr>(bTensorTy.getEncoding());
  intrinsicName = maybeWmmaIntrinsic->name;

  auto repA = wmmaLayout.getRepForOperand(aTensorTy.getShape(), kDim, 0);
  auto repB = wmmaLayout.getRepForOperand(bTensorTy.getShape(), kDim, 1);

  assert(repA[2] == repB[1]);

  Value loadedA = adaptor.getA();
  Value loadedB = adaptor.getB();
  Value loadedC = adaptor.getC();
  auto numRepM = repA[1];
  auto numRepN = repB[2];
  auto numRepK = repA[2];
  auto numRepB = repA[0];

  // If kDim > kDimTensor, we need add zeros to the kBase vector. The amount of
  // zeros is determined by kBase * (1 - kDimTensor / kDim)
  auto kBase = maybeWmmaIntrinsic->kBase;
  auto kDimTensor = aTensorTy.getShape().back();
  auto paddingFactor = kDim > kDimTensor ? (kDim / kDimTensor) : 1;
  auto kPadding = kBase - kBase / paddingFactor;

  ValueTable ha = getValuesFromDotOperandLayoutStruct(
      rewriter, typeConverter, wmmaVer, loadedA, numRepB, numRepM, numRepK,
      kBase, kPadding, aTensorTy.getElementType(), loc);
  ValueTable hb = getValuesFromDotOperandLayoutStruct(
      rewriter, typeConverter, wmmaVer, loadedB, numRepB, numRepN, numRepK,
      kBase, kPadding, aTensorTy.getElementType(), loc);
  auto dstElemTy = dTensorTy.getElementType();
  auto fc = unpackLLElements(loc, loadedC, rewriter);

  unsigned warpSize = gpu::lookupThreadsPerWarp(rewriter);
  constexpr unsigned vgprElemBitWidth = 32;
  unsigned paddedOutputElemSize =
      wmmaVer == 1 ? vgprElemBitWidth / dstElemTy.getIntOrFloatBitWidth() : 1;
  // compute number of output elements that each thread holds for one WMMA
  // instruction.
  auto elemsPerVec = mnkDim[0] * mnkDim[1] * paddedOutputElemSize / warpSize;
  auto dElemsToStorePerThread = mnkDim[0] * mnkDim[1] / warpSize;
  auto vecTy = vec_ty(dstElemTy, elemsPerVec);

  bool tied = numRepM % 2 == 0 && paddedOutputElemSize == 2;
  int tiedGroup = tied ? 2 : 1;
  if (tied)
    intrinsicName += ".tied";

  for (int b = 0; b < numRepB; ++b) {
    for (int m = 0; m < numRepM / tiedGroup; ++m) {
      for (int n = 0; n < numRepN; ++n) {
        auto batchOffIdx = b * numRepM * numRepN * dElemsToStorePerThread;
        auto nRepOffId = n * dElemsToStorePerThread;
        auto nBatchOffSum = nRepOffId + batchOffIdx;

        Value acc = tb.undef(vecTy);
        for (unsigned v = 0; v < dElemsToStorePerThread; ++v) {
          for (int subTied = 0; subTied < tiedGroup; ++subTied) {
            auto mRepOffId =
                (m * tiedGroup + subTied) * numRepN * dElemsToStorePerThread;
            auto fcThreadOffIdx = nBatchOffSum + mRepOffId;
            acc = tb.insert_element(
                vecTy, acc, fc[fcThreadOffIdx + v],
                tb.i32_val(v * paddedOutputElemSize + subTied));
          }
        }
        for (size_t k = 0; k < numRepK; ++k) {
          for (int subTied = 0; subTied < tiedGroup; ++subTied) {
            auto optTied =
                tied ? std::optional<bool>(subTied != 0) : std::nullopt;
            acc = wmmaLayout.getIsTransposed()
                      ? generateWMMAOp(rewriter, loc, wmmaVer, hb[{b, n, k}],
                                       ha[{b, m * tiedGroup + subTied, k}], acc,
                                       bTensorTy.getElementType(),
                                       aTensorTy.getElementType(), dstElemTy,
                                       intrinsicName, optTied)
                      : generateWMMAOp(rewriter, loc, wmmaVer,
                                       ha[{b, m * tiedGroup + subTied, k}],
                                       hb[{b, n, k}], acc,
                                       aTensorTy.getElementType(),
                                       bTensorTy.getElementType(), dstElemTy,
                                       intrinsicName, optTied);
          }
        }
        for (unsigned v = 0; v < dElemsToStorePerThread; ++v) {
          for (int subTied = 0; subTied < tiedGroup; ++subTied) {
            auto mRepOffId =
                (m * tiedGroup + subTied) * numRepN * dElemsToStorePerThread;
            auto fcThreadOffIdx = nBatchOffSum + mRepOffId;
            fc[fcThreadOffIdx + v] = tb.extract_element(
                dstElemTy, acc, tb.i32_val(v * paddedOutputElemSize + subTied));
          }
        }
      }
    }
  }

  // replace with new packed result
  Type structTy = LLVM::LLVMStructType::getLiteral(
      wmmaLayout.getContext(), SmallVector<Type>(fc.size(), dstElemTy));
  Value res = packLLElements(loc, typeConverter, fc, rewriter, structTy);

  rewriter.replaceOp(op, res);
  return success();
}

LogicalResult convertScaledDot(triton::DotScaledOp op,
                               triton::DotScaledOp::Adaptor adaptor,
                               ConversionPatternRewriter &rewriter,
                               const LLVMTypeConverter *typeConverter) {
  auto wmmaLayout = cast<AMDWmmaEncodingAttr>(
      cast<RankedTensorType>(op.getResult().getType()).getEncoding());
  int wmmaVer = wmmaLayout.getVersion();
  assert(wmmaVer >= 2 && "Scaled dot not supported for wmma1");

  auto warpsPerCTA = wmmaLayout.getWarpsPerCTA();
  auto mnkDim = wmmaLayout.getInstrShape();

  FailureOr<WmmaIntrinsic> maybeWmmaIntrinsic;
  std::string intrinsicName;

  auto loc = op.getLoc();
  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  Value a = op.getA();
  Value b = op.getB();
  Value aScale = op.getAScale();
  Value bScale = op.getBScale();
  Value d = op.getD();
  auto aTensorTy = cast<RankedTensorType>(a.getType());
  auto aScaleTensorTy = cast<RankedTensorType>(aScale.getType());
  auto bTensorTy = cast<RankedTensorType>(b.getType());
  auto bScaleTensorTy = cast<RankedTensorType>(bScale.getType());
  auto dTensorTy = cast<RankedTensorType>(d.getType());
  auto elemTy = aTensorTy.getElementType();
  const auto rank = aTensorTy.getShape().size();

  if (wmmaVer == 2) {
    auto dElemTy = dTensorTy.getElementType();
     maybeWmmaIntrinsic = wmmaLayout.getIsTransposed()
            ? WmmaIntrinsic::get(wmmaVer, mnkDim[1], mnkDim[0], mnkDim[2],
                                 elemTy, elemTy, dElemTy)
            : WmmaIntrinsic::get(wmmaVer, mnkDim[0], mnkDim[1], mnkDim[2],
                                 elemTy, elemTy, dElemTy);
    if (failed(maybeWmmaIntrinsic)) {
      return op.emitError(
          "no matching matrix core intrinsic due to unsupported element type");
    }
    unsigned kDim = maybeWmmaIntrinsic->kDim;
    intrinsicName = maybeWmmaIntrinsic->name;
    unsigned kBase = maybeWmmaIntrinsic->kBase;
    assert (kBase == 8);
  }

  unsigned kDim = mnkDim[2];
  unsigned kBase = (wmmaVer == 2) ? 8 : 64;

  bool isFp4A = op.getAElemType() == triton::ScaleDotElemType::E2M1;
  int kBaseA = isFp4A ? kBase / 2 : kBase;
  int kDimA = isFp4A ? kDim / 2 : kDim;

  bool isFp4B = op.getBElemType() == triton::ScaleDotElemType::E2M1;
  int kBaseB = isFp4B ? kBase / 2 : kBase;
  int kDimB = isFp4B ? kDim / 2 : kDim;

  bool isFp6A = (op.getAElemType() == triton::ScaleDotElemType::E2M3) ||
                (op.getAElemType() == triton::ScaleDotElemType::E3M2);
  bool isFp6B = (op.getBElemType() == triton::ScaleDotElemType::E2M3) ||
                (op.getBElemType() == triton::ScaleDotElemType::E3M2);
  if (isFp6A || isFp6B)
    return op.emitError("NYI: FP6 scaled dot");

  auto repA = wmmaLayout.getRepForOperand(aTensorTy.getShape(), kDimA, 0);
  auto repB = wmmaLayout.getRepForOperand(bTensorTy.getShape(), kDimB, 1);

  auto tilesPerWarp = wmmaLayout.getTilesPerWarp();

  assert(repA[2] == repB[1]);

  Value loadedA = adaptor.getA();
  Value loadedAScale = adaptor.getAScale();
  Value loadedB = adaptor.getB();
  Value loadedBScale = adaptor.getBScale();
  Value loadedC = adaptor.getC();
  auto numRepM = repA[1];
  auto numRepN = repB[2];
  auto numRepK = repA[2];
  auto numRepB = repA[0];

  // If kDim > kDimTensor, we need add zeros to the kBase vector. The amount of
  // zeros is determined by kBase * (1 - kDimTensor / kDim)
  auto kDimTensorA = aTensorTy.getShape().back();
  auto paddingFactor = kDimA > kDimTensorA ? (kDimA / kDimTensorA) : 1;
  auto kPaddingA = kBaseA - kBaseA / paddingFactor;
  auto kPaddingB = kBaseB - kBaseB / paddingFactor;
  auto KBaseScale = wmmaVer==2 ? 1 : 4;
  auto kBaseScaleInv = wmmaVer==2 ? 1 : 0;
  // numRepB=1 numRepM=1 numRepK=1 numRepK=8 tilesPerWarp[rank-2]=1 tilesPerWarp[rank-1]=1
  // ha,hb are [8,8]
  // loadedA, loadedB are [64]
  ValueTable ha = getValuesFromDotOperandLayoutStruct(
      rewriter, typeConverter, wmmaVer, loadedA, numRepB, numRepM, numRepK,
      kBaseA, kPaddingA, aTensorTy.getElementType(), loc);
  ValueTable hb = getValuesFromDotOperandLayoutStruct(
      rewriter, typeConverter, wmmaVer, loadedB, numRepB, numRepN, numRepK,
      kBaseB, kPaddingB, bTensorTy.getElementType(), loc);
  ValueTable sa = getValuesFromDotOperandLayoutStruct(
      rewriter, typeConverter, wmmaVer, loadedAScale, numRepB,
      numRepM / tilesPerWarp[0], numRepK, KBaseScale, 0,
      aScaleTensorTy.getElementType(), loc, kBaseScaleInv);
  // loadedBScale is [4]
  // sb is [8]

  ValueTable sb;
  if (wmmaVer == 2)
    sb = getValuesFromDotOperandLayoutStruct_ScaleShuffle(
      rewriter, typeConverter, wmmaVer, loadedBScale, numRepB,
      numRepN / tilesPerWarp[1], numRepK, KBaseScale, 0,
      bScaleTensorTy.getElementType(), loc);
  else
    sb = getValuesFromDotOperandLayoutStruct(
      rewriter, typeConverter, wmmaVer, loadedBScale, numRepB,
      numRepN / tilesPerWarp[1], numRepK, KBaseScale, 0,
      bScaleTensorTy.getElementType(), loc, kBaseScaleInv);
  auto dstElemTy = dTensorTy.getElementType();
  auto fc = unpackLLElements(loc, loadedC, rewriter);

  Type scaledAElemType =
      LLVM::AMD::scaleDotElemTypeToMLIRType(op.getContext(), op.getAElemType());
  Type scaledBElemType =
      LLVM::AMD::scaleDotElemTypeToMLIRType(op.getContext(), op.getBElemType());

  unsigned warpSize = gpu::lookupThreadsPerWarp(rewriter);
  // compute number of output elements that each thread holds for one WMMA
  // instruction.
  auto elemsPerVec = mnkDim[0] * mnkDim[1] / warpSize;
  auto dElemsToStorePerThread = mnkDim[0] * mnkDim[1] / warpSize;
  auto vecTy = vec_ty(dstElemTy, elemsPerVec);
  Value lane_id = rewriter.create<LLVM::AndOp>(loc, rewriter.create<ROCDL::ThreadIdXOp>(loc, i32_ty), tb.i32_val(16));
  lane_id = tb.lshr(lane_id, tb.i32_val(1));

  for (int b = 0; b < numRepB; ++b) {
    for (int m = 0; m < numRepM; ++m) {
      for (int n = 0; n < numRepN; ++n) {
        auto batchOffIdx = b * numRepM * numRepN * dElemsToStorePerThread;
        auto mRepOffId = m * numRepN * dElemsToStorePerThread;
        auto nRepOffId = n * dElemsToStorePerThread;
        auto fcThreadOffIdx = batchOffIdx + mRepOffId + nRepOffId;

        Value zeroAcc = rewriter.create<LLVM::ConstantOp>(loc, vecTy, rewriter.getZeroAttr(vecTy));
        Value acc = tb.undef(vecTy);
        for (unsigned v = 0; v < dElemsToStorePerThread; ++v) {
          acc = tb.insert_element(vecTy, acc, fc[fcThreadOffIdx + v],
                                  tb.i32_val(v));
        }

        Value v_scale = tb.undef(vecTy);

        int scaleOpSelA = m % tilesPerWarp[rank - 2];
        int scaleOpSelB = n % tilesPerWarp[rank - 1];
        if (wmmaVer >= 3) {
          for (size_t k = 0; k < numRepK; k++) {
            // Native v3
            acc = wmmaLayout.getIsTransposed()
              ? generateScaledWMMAIntrinsic(
                    rewriter, loc, hb[{b, n, k}],
                    sb[{b, n / tilesPerWarp[rank - 1], k}], ha[{b, m, k}],
                    sa[{b, m / tilesPerWarp[rank - 2], k}], acc,
                    scaledBElemType, scaledAElemType, dstElemTy,
                    KBaseScale, scaleOpSelB, scaleOpSelA, wmmaVer)
              : generateScaledWMMAIntrinsic(
                    rewriter, loc, ha[{b, m, k}],
                    sa[{b, m / tilesPerWarp[rank - 2], k}], hb[{b, n, k}],
                    sb[{b, n / tilesPerWarp[rank - 1], k}], acc,
                    scaledAElemType, scaledAElemType, dstElemTy,
                    KBaseScale, scaleOpSelA, scaleOpSelB, wmmaVer);
            }
          } else {
            /***
             * 
             *  We compute a M=16 K=128 N=16 GEMM per warp (output shape 16*16).
             * 
             *  Each warp receives 16x128 values of A, 16x128 values of B, 
             * 16x4 values of scale_a, and 16x4 values of scale_b. 
             * 
             * Each thread receives 16x4 values of A, 16x4 values of B, and 4 scales for each.
             * 
             * Full warp produces 32 threads * nRepK=8 * elemsPerVec=8 floats (accumulated to 32*8).
             * 
             * These 2048 floats are then scaled by 1024 different scales (since block scale is 16,
             * every 32 consecutive inputs share a scale, so the same scale is reused for two intrinsics.)
             * 
             * Each of 32 threads uses 32 scale pair combinations. It uses 4 'a' scales  (repeatedly), and 32
             * different 'b' scales
             * 
             * */
            // v2: Unscaled F8 WMMA + post-scale
/*
            acc = wmmaLayout.getIsTransposed()
              ? generateWMMAOp(rewriter, loc, wmmaVer, hb[{b, n, k}], ha[{b, m, k}],
                               acc, bTensorTy.getElementType(), aTensorTy.getElementType(),
                               dstElemTy, intrinsicName, std::nullopt)
              : generateWMMAOp(rewriter, loc, wmmaVer, ha[{b, m, k}], hb[{b, n, k}],
                               acc, aTensorTy.getElementType(), bTensorTy.getElementType(),
                               dstElemTy, intrinsicName, std::nullopt);
*/
          for (size_t k = 0; k < numRepK; k+=2) {

            Value tileAcc = wmmaLayout.getIsTransposed()
              ? generateWMMAOp(rewriter, loc, wmmaVer, hb[{b, n, k}], ha[{b, m, k}],
                               zeroAcc, bTensorTy.getElementType(), aTensorTy.getElementType(),
                               dstElemTy, intrinsicName, std::nullopt)
              : generateWMMAOp(rewriter, loc, wmmaVer, ha[{b, m, k}], hb[{b, n, k}],
                               zeroAcc, aTensorTy.getElementType(), bTensorTy.getElementType(),
                               dstElemTy, intrinsicName, std::nullopt);

            tileAcc = wmmaLayout.getIsTransposed()
              ? generateWMMAOp(rewriter, loc, wmmaVer, hb[{b, n, k+1}], ha[{b, m, k+1}],
                               tileAcc, bTensorTy.getElementType(), aTensorTy.getElementType(),
                               dstElemTy, intrinsicName, std::nullopt)
              : generateWMMAOp(rewriter, loc, wmmaVer, ha[{b, m, k+1}], hb[{b, n, k+1}],
                               tileAcc, aTensorTy.getElementType(), bTensorTy.getElementType(),
                               dstElemTy, intrinsicName, std::nullopt);

            Value sa_lane = tb.shl(sa[{b, m / tilesPerWarp[rank - 2], k}], tb.i32_val(23));
            Value sa_f32 = rewriter.create<LLVM::BitcastOp>(loc, f32_ty, sa_lane);

            for (unsigned i=0; i<elemsPerVec; i++) {
              Value sb_lane_k = sb[{b, n / tilesPerWarp[rank - 1], i}];
              auto elem = tb.and_(tb.lshr(sb_lane_k, tb.i32_val(k*4)), tb.i32_val(0xFF));
              //Value sb_lane = mlir::LLVM::AMD::shuffleIdx(loc, rewriter, sb_lane_k, tb.add(tb.i32_val(i), lane_id), ISAFamily::RDNA4);
              Value sb_f32 = rewriter.create<LLVM::BitcastOp>(loc, f32_ty, tb.shl(elem, tb.i32_val(23)));
              v_scale = tb.insert_element(vecTy, v_scale, tb.fmul(sb_f32, sa_f32), tb.i32_val(i));
            }
            acc = tb.fma(tileAcc, v_scale, acc);
          }
        }
      
        for (unsigned v = 0; v < dElemsToStorePerThread; ++v) {
          fc[fcThreadOffIdx + v] =
              tb.extract_element(dstElemTy, acc, tb.i32_val(v));
        }
      }
    }
  }
  Type structTy = LLVM::LLVMStructType::getLiteral(
      wmmaLayout.getContext(), SmallVector<Type>(fc.size(), dstElemTy));
  Value res = packLLElements(loc, typeConverter, fc, rewriter, structTy);

  rewriter.replaceOp(op, res);
  return success();
}

} // namespace

LogicalResult convertWMMA(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                          const LLVMTypeConverter *typeConverter,
                          ConversionPatternRewriter &rewriter) {
  auto rankedTType = [](Value tensor) {
    return cast<RankedTensorType>(tensor.getType());
  };

  assert(isa<DotOperandEncodingAttr>(rankedTType(op.getA()).getEncoding()) &&
         isa<DotOperandEncodingAttr>(rankedTType(op.getB()).getEncoding()) &&
         "Both $a and %b should be DotOperand layout.");

  auto cTensorTy = rankedTType(op.getC());
  auto dTensorTy = rankedTType(op.getD());
  assert(isa<AMDWmmaEncodingAttr>(cTensorTy.getEncoding()) &&
         "Currently, we only support $c with a wmma layout.");

  assert(cTensorTy.getShape()[0] == dTensorTy.getShape()[0] &&
         cTensorTy.getShape()[1] == dTensorTy.getShape()[1] &&
         "DotOp's $c operand should pass the same number of values as $d");

  return convertDot(op, adaptor, rewriter, typeConverter);
}

LogicalResult convertScaledWMMA(triton::DotScaledOp op,
                                triton::DotScaledOp::Adaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter) {
  assert(isa<LinearEncodingAttr>(op.getAScale().getType().getEncoding()) &&
         isa<LinearEncodingAttr>(op.getBScale().getType().getEncoding()) &&
         "Both LhsScale and RhsScale should be linear layout.");

  auto cTensorTy = op.getC().getType();
  auto dTensorTy = op.getD().getType();
  assert(isa<AMDWmmaEncodingAttr>(cTensorTy.getEncoding()) &&
         "Currently, we only support C with a wmma layout.");

  assert(cTensorTy.getShape()[0] == dTensorTy.getShape()[0] &&
         cTensorTy.getShape()[1] == dTensorTy.getShape()[1] &&
         "DotOp's C operand should pass the same number of values as D.");

  auto loc = op.getLoc();
  auto wmmaLayout = cast<AMDWmmaEncodingAttr>(
      cast<RankedTensorType>(op.getResult().getType()).getEncoding());
  return convertScaledDot(op, adaptor, rewriter, typeConverter);
}
} // namespace mlir::triton::AMD
