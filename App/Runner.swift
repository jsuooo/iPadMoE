import SwiftUI
import UniformTypeIdentifiers

// C++ calls run on one serial queue. Only moe_cancel is called concurrently.
final class EngineWorker: @unchecked Sendable {
    let handle = moe_create()!
    let queue = DispatchQueue(label: "iPadMoE.inference", qos: .userInitiated)
    var source: ModelSource? // queue confined; owns all file/folder access
    deinit {
        moe_destroy(handle)
    }
}
private final class StreamBuffer {
    var data = Data()
    var lastUpdate = Date.distantPast
    let update: (String) -> Void
    init(_ update: @escaping (String) -> Void) { self.update = update }
}
private let onPiece: moe_piece_callback = { bytes, count, opaque in
    guard let bytes, let opaque else { return false }
    let buffer = Unmanaged<StreamBuffer>.fromOpaque(opaque).takeUnretainedValue()
    buffer.data.append(Data(bytes: bytes, count: count))
    let now = Date()
    if now.timeIntervalSince(buffer.lastUpdate) >= 0.1,
       let text = String(data: buffer.data, encoding: .utf8) {
        buffer.lastUpdate = now; buffer.update(text)
    }
    return true
}

enum GenerationInterruption: String {
    case user = "사용자가 중지함"
    case background = "앱이 백그라운드로 이동해 중지됨"
    case memoryPressure = "iPadOS 메모리 부족 경고로 중지됨"
}

@MainActor
final class Runner: ObservableObject {
    @Published var busy = false
    @Published var ready = false
    @Published var executionBackend = "모델 없음"
    private var interruption: GenerationInterruption?
    @Published var status = "GGUF 파일 또는 분할 모델 폴더를 선택하세요."
    @Published var folderModels: [ModelSource] = []
    @Published var choosingModel = false
    @Published var output = ""
    @Published var prompt = "안녕하세요. 간단히 자기소개해 주세요."
    @Published var cacheMiB = 512
    @Published var context = 1024
    @Published var maxTokens = 256
    @Published var unlimitedOutput = true
    private let worker = EngineWorker()

    func load(_ url: URL) {
        load(ModelSource(url: url, access: ScopedAccess(url)))
    }
    func chooseFolder(_ folder: URL) {
        guard !busy else { return }
        busy = true; status = "폴더에서 GGUF 모델을 찾는 중…"
        let worker = worker
        worker.queue.async {
            do {
                let models = try ModelSource.inFolder(folder)
                DispatchQueue.main.async {
                    self.busy = false
                    if models.count == 1 { self.load(models[0]) }
                    else if models.isEmpty {
                        self.status = "GGUF를 찾지 못했습니다. 모든 조각과 첫 조각(-00001-of-XXXXX.gguf)을 같은 폴더에 넣으세요."
                    } else {
                        self.folderModels = models; self.choosingModel = true
                        self.status = "불러올 모델을 선택하세요."
                    }
                }
            } catch {
                let message = error.localizedDescription
                DispatchQueue.main.async { self.busy = false; self.status = message }
            }
        }
    }
    func dismissModelPicker() {
        choosingModel = false; folderModels = []
    }
    func load(_ source: ModelSource) {
        guard !busy else { return }
        dismissModelPicker()
        interruption = nil
        busy = true; ready = false; output = ""; status = "모든 조각을 확인하고 모델과 캐시를 여는 중…"
        let cache = cacheMiB, ctx = context, worker = worker
        worker.queue.async {
            // Retain the old source grant until moe_load frees its previous mmap.
            let ok = source.url.withUnsafeFileSystemRepresentation { path in
                moe_load(worker.handle, path, Int32(cache), Int32(ctx))
            }
            worker.source = ok ? source : nil
            let error = String(cString: moe_error(worker.handle))
            let backend = String(cString: moe_execution_backend(worker.handle))
            DispatchQueue.main.async {
                self.executionBackend = backend
                self.busy = false; self.ready = ok
                self.status = ok ? "\(source.url.lastPathComponent) · 캐시 \(cache) MiB · 문맥 \(ctx)" : (self.interruption?.rawValue ?? error)
            }
        }
    }
    func generate() {
        guard ready && !busy && !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        interruption = nil
        busy = true; output = ""; status = "생성 중… (각 요청은 독립된 대화입니다)"
        let text = prompt, limit = unlimitedOutput ? 0 : maxTokens, worker = worker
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
            let reason: String
            switch moe_last_stop_reason(worker.handle) {
            case MOE_STOP_EOS: reason = "모델 응답 종료"
            case MOE_STOP_LIMIT: reason = "지정 토큰 수 도달"
            case MOE_STOP_CANCELLED: reason = "중지됨"
            case MOE_STOP_CALLBACK: reason = "중지됨"
            default: reason = "종료"
            }
            let rollovers = moe_context_rollovers(worker.handle)
            let resultStatus = String(format: "%@ · %.1f초 · 문맥 재계산 %d회", reason, seconds, rollovers)
            DispatchQueue.main.async {
                self.output = finalText; self.busy = false
                if !ok { self.status = error }
                else if let interruption = self.interruption {
                    self.status = String(format: "%@ · %.1f초", interruption.rawValue, seconds)
                } else { self.status = resultStatus }
            }
        }
    }
    func stop(reason: GenerationInterruption = .user) {
        guard busy else { return }
        // Keep the first actual interruption, rather than replacing it with later events.
        if interruption == nil { interruption = reason }
        moe_cancel(worker.handle)
    }
    func unload() {
        guard !busy else { stop(); return }
        busy = true; ready = false
        let worker = worker
        worker.queue.async {
            moe_unload(worker.handle)
            worker.source = nil
            DispatchQueue.main.async {
                self.busy = false; self.executionBackend = "모델 없음"
                self.status = "모델을 해제했습니다."
            }
        }
    }
}
