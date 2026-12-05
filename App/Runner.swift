import SwiftUI
import UniformTypeIdentifiers

// C++ calls run on one serial queue. Only moe_cancel is called concurrently.
final class EngineWorker: @unchecked Sendable {
    let handle = moe_create()!
    let queue = DispatchQueue(label: "iPadMoE.inference", qos: .userInitiated)
    var scopedURL: URL? // queue confined
    deinit {
        moe_destroy(handle)
        scopedURL?.stopAccessingSecurityScopedResource()
    }
}
private final class StreamBuffer {
    var data = Data()
    let update: (String) -> Void
    init(_ update: @escaping (String) -> Void) { self.update = update }
}
private let onPiece: moe_piece_callback = { bytes, count, opaque in
    guard let bytes, let opaque else { return false }
    let buffer = Unmanaged<StreamBuffer>.fromOpaque(opaque).takeUnretainedValue()
    buffer.data.append(UnsafeBufferPointer(start: UnsafePointer<UInt8>(OpaquePointer(bytes)), count: count))
    if let text = String(data: buffer.data, encoding: .utf8) { buffer.update(text) }
    return true
}

@MainActor
final class Runner: ObservableObject {
    @Published var busy = false
    @Published var ready = false
    @Published var status = "단일 GGUF 파일을 선택하세요."
    @Published var output = ""
    @Published var prompt = "안녕하세요. 간단히 자기소개해 주세요."
    @Published var cacheMiB = 512
    @Published var context = 1024
    @Published var maxTokens = 256
    private let worker = EngineWorker()

    func load(_ url: URL) {
        guard !busy else { return }
        busy = true; ready = false; output = ""; status = "모델과 캐시를 여는 중…"
        let cache = cacheMiB, ctx = context, worker = worker
        worker.queue.async {
            // Keep the previous scope alive until C++ frees its old mmap.
            let oldURL = worker.scopedURL
            let scoped = url.startAccessingSecurityScopedResource()
            let ok = url.withUnsafeFileSystemRepresentation { path in
                moe_load(worker.handle, path, Int32(cache), Int32(ctx))
            }
            oldURL?.stopAccessingSecurityScopedResource()
            worker.scopedURL = scoped ? url : nil
            if !ok { worker.scopedURL?.stopAccessingSecurityScopedResource(); worker.scopedURL = nil }
            let error = String(cString: moe_error(worker.handle))
            DispatchQueue.main.async {
                self.busy = false; self.ready = ok
                self.status = ok ? "\(url.lastPathComponent) · 캐시 \(cache) MiB · 문맥 \(ctx)" : error
            }
        }
    }
    func generate() {
        guard ready && !busy && !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        busy = true; output = ""; status = "생성 중… (각 요청은 독립된 대화입니다)"
        let text = prompt, limit = maxTokens, worker = worker
        worker.queue.async {
            let start = Date()
            let buffer = StreamBuffer { text in
                DispatchQueue.main.async { self.output = text }
            }
            let ref = Unmanaged.passRetained(buffer)
            let ok = text.withCString { moe_generate(worker.handle, $0, Int32(limit), onPiece, ref.toOpaque()) }
            ref.release()
            let error = String(cString: moe_error(worker.handle))
            let finalText = String(decoding: buffer.data, as: UTF8.self)
            let seconds = Date().timeIntervalSince(start)
            DispatchQueue.main.async {
                self.output = finalText; self.busy = false
                self.status = ok ? String(format: "종료 · %.1f초 · 중지/최대 길이/EOS 포함", seconds) : error
            }
        }
    }
    func stop() { moe_cancel(worker.handle) }
    func unload() {
        guard !busy else { stop(); return }
        busy = true; ready = false
        let worker = worker
        worker.queue.async {
            moe_unload(worker.handle)
            worker.scopedURL?.stopAccessingSecurityScopedResource(); worker.scopedURL = nil
            DispatchQueue.main.async { self.busy = false; self.status = "모델을 해제했습니다." }
        }
    }
}
