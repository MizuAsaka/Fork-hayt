#!/bin/sh
# Direct SSA -> AIR 2.7 / MTLB v2.8 GPU execution parity check on Apple Silicon.
# Skips GPU dispatch cleanly on headless/paravirtual runners (CI).
set -eu
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

HAYT_AIR_DUMP_DIR="$tmp" cargo test -p hayt-shader --locked --lib emit::air::lower::tests::air_direct_dump_fixture -- --ignored --exact >/dev/null

cat > "$tmp/check.swift" <<'SWIFT'
import Foundation
import Metal

let dir = CommandLine.arguments[1]
let mtlbURL = URL(fileURLWithPath: dir).appendingPathComponent("alu_root_uav.metallib")
let hairURL = URL(fileURLWithPath: dir).appendingPathComponent("alu_root_uav.hair")

guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7) else {
    print("air-direct: no Apple Silicon Metal device (paravirtual/headless); skipping GPU dispatch")
    exit(0)
}

// 1. Validate HAIR envelope framing.
let hairData = try Data(contentsOf: hairURL)
precondition(hairData.count >= 16)
precondition(hairData[0...3] == Data("HAIR".utf8))
let elen = hairData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) }
let jlen = hairData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) }
let mlen = hairData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self) }
precondition(16 + Int(elen) + Int(jlen) + Int(mlen) == hairData.count)

// 2. Load MTLB v2.8 directly via newLibraryWithData (bypassing libmetalirconverter).
let mtlbData = try Data(contentsOf: mtlbURL)
let tLoad0 = CFAbsoluteTimeGetCurrent()
let dispatchData = mtlbData.withUnsafeBytes { raw in
    DispatchData(bytes: raw)
}
let lib = try device.makeLibrary(data: dispatchData)
let fn = lib.makeFunction(name: "main")!
let pso = try device.makeComputePipelineState(function: fn)
let loadUs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1_000_000.0

// 3. Dispatch with real top_level_global_ab (buffer 2) containing K=1337 + root UAV gpuAddress at offset 16.
let count = 64
let kConst: UInt32 = 1337
let outBuf = device.makeBuffer(length: count * 4, options: .storageModeShared)!
memset(outBuf.contents(), 0xaa, count * 4)

let topAB = device.makeBuffer(length: 32, options: .storageModeShared)!
memset(topAB.contents(), 0, 32)
topAB.contents().storeBytes(of: kConst, toByteOffset: 0, as: UInt32.self)
topAB.contents().storeBytes(of: outBuf.gpuAddress, toByteOffset: 16, as: UInt64.self)

let dummyHeap = device.makeBuffer(length: 64, options: .storageModeShared)!

let queue = device.makeCommandQueue()!
let cb = queue.makeCommandBuffer()!
let enc = cb.makeComputeCommandEncoder()!
enc.setComputePipelineState(pso)
enc.setBuffer(dummyHeap, offset: 0, index: 0) // res_desc_heap_ab
enc.setBuffer(dummyHeap, offset: 0, index: 1) // smp_desc_heap_ab
enc.setBuffer(topAB, offset: 0, index: 2)     // top_level_global_ab
enc.useResource(outBuf, usage: .write)
let tGpu0 = CFAbsoluteTimeGetCurrent()
enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: count, height: 1, depth: 1))
enc.endEncoding()
cb.commit()
cb.waitUntilCompleted()
let gpuUs = (CFAbsoluteTimeGetCurrent() - tGpu0) * 1_000_000.0
precondition(cb.status == .completed, "GPU command buffer failed: \(String(describing: cb.error))")

let ptr = outBuf.contents().bindMemory(to: UInt32.self, capacity: count)
for tid in 0..<count {
    let expected = (UInt32(tid) &* 3 &+ kConst) ^ 0x5a
    precondition(ptr[tid] == expected, "tid \(tid): got \(ptr[tid]), expected \(expected)")
}

print(String(format: "air-direct: PASS (64/64 bit-exact on %@, load+PSO=%.0f us, dispatch=%.0f us, mtlb=%d B)",
             device.name, loadUs, gpuUs, mtlbData.count))

// 4. Verify Metal binary archive serialization (gpuarchiver compatibility).
let baDesc = MTLBinaryArchiveDescriptor()
let ba = try device.makeBinaryArchive(descriptor: baDesc)
let cpd = MTLComputePipelineDescriptor()
cpd.computeFunction = fn
try ba.addComputePipelineFunctions(descriptor: cpd)
let baOut = URL(fileURLWithPath: dir).appendingPathComponent("out.ba.metallib")
try ba.serialize(to: baOut)
let baBytes = (try FileManager.default.attributesOfItem(atPath: baOut.path)[.size] as? Int) ?? 0
precondition(baBytes > 0, "MTLBinaryArchive output was empty")
print("air-direct: MTLBinaryArchive serialize OK (\(baBytes) B)")

if #available(macOS 26.0, *) {
    let sdesc = MTL4PipelineDataSetSerializerDescriptor()
    sdesc.configuration = .captureBinaries
    let ser = device.makePipelineDataSetSerializer(descriptor: sdesc)
    let cdesc = MTL4CompilerDescriptor()
    cdesc.pipelineDataSetSerializer = ser
    let comp = try device.makeCompiler(descriptor: cdesc)
    let fdesc = MTL4LibraryFunctionDescriptor()
    fdesc.library = lib
    fdesc.name = "main"
    let m4d = MTL4ComputePipelineDescriptor()
    m4d.computeFunctionDescriptor = fdesc
    _ = try comp.makeComputePipelineState(descriptor: m4d, compilerTaskOptions: nil)
    let m4Out = URL(fileURLWithPath: dir).appendingPathComponent("out.mtl4.metallib")
    try ser.serializeAsArchiveAndFlush(url: m4Out)
    let m4Bytes = (try FileManager.default.attributesOfItem(atPath: m4Out.path)[.size] as? Int) ?? 0
    precondition(m4Bytes > 0, "MTL4 archive output was empty")
    print("air-direct: MTL4 serializeAsArchiveAndFlush OK (\(m4Bytes) B)")
}

// 5. Verify FirstbitLo (32), FirstbitHi (33), convergent barrier, and SRV/UAV root_ptr kind separation.
let fbURL = URL(fileURLWithPath: dir).appendingPathComponent("firstbit_check.metallib")
let fbData = try Data(contentsOf: fbURL)
let fbLib = try device.makeLibrary(data: fbData.withUnsafeBytes { DispatchData(bytes: $0) })
let fbFn = fbLib.makeFunction(name: "main")!
let fbPso = try device.makeComputePipelineState(function: fbFn)
let inputs: [UInt32] = [0, 1, 2, 0x8000_0000, 0x0010_0100, 0x0000_0080, 0xffff_ffff, 0x0000_0010]
let inBuf = device.makeBuffer(bytes: inputs, length: inputs.count * 4, options: .storageModeShared)!
let resBuf = device.makeBuffer(length: inputs.count * 8, options: .storageModeShared)!
let fbTop = device.makeBuffer(length: 16, options: .storageModeShared)!
fbTop.contents().storeBytes(of: inBuf.gpuAddress, toByteOffset: 0, as: UInt64.self)
fbTop.contents().storeBytes(of: resBuf.gpuAddress, toByteOffset: 8, as: UInt64.self)
let fbCb = queue.makeCommandBuffer()!
let fbEnc = fbCb.makeComputeCommandEncoder()!
fbEnc.setComputePipelineState(fbPso)
fbEnc.setBuffer(dummyHeap, offset: 0, index: 0)
fbEnc.setBuffer(dummyHeap, offset: 0, index: 1)
fbEnc.setBuffer(fbTop, offset: 0, index: 2)
fbEnc.useResource(inBuf, usage: .read)
fbEnc.useResource(resBuf, usage: .write)
fbEnc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: inputs.count, height: 1, depth: 1))
fbEnc.endEncoding()
fbCb.commit()
fbCb.waitUntilCompleted()
precondition(fbCb.status == .completed, "firstbit GPU cb failed: \(String(describing: fbCb.error))")
let fbPtr = resBuf.contents().bindMemory(to: Int32.self, capacity: inputs.count * 2)
for i in 0..<inputs.count {
    let x = inputs[i]
    let expLo: Int32 = x == 0 ? -1 : Int32(x.trailingZeroBitCount)
    let expHi: Int32 = x == 0 ? -1 : Int32(31 - x.leadingZeroBitCount)
    precondition(fbPtr[i * 2] == expLo && fbPtr[i * 2 + 1] == expHi,
                 "firstbit[\(i)] x=\(String(x, radix: 16)): got (\(fbPtr[i*2]), \(fbPtr[i*2+1])), expected (\(expLo), \(expHi))")
}
print("air-direct: firstbit_check PASS (8/8 bit-exact incl. 0 -> -1, 0x80000000 -> 31, SRV/UAV t0/u0 distinct)")
SWIFT

swift "$tmp/check.swift" "$tmp"
