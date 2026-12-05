import SwiftUI
import UniformTypeIdentifiers

@main
struct iPadMoEApp: App {
    @StateObject private var runner = Runner()
    @Environment(\.scenePhase) private var phase
    var body: some Scene {
        WindowGroup {
            ContentView(runner: runner)
                .onChange(of: phase) { newPhase in
                    if newPhase != .active { runner.stop() }
                }
                .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                    runner.stop()
                }
        }
    }
}
struct ContentView: View {
    @ObservedObject var runner: Runner
    @State private var importing = false
    var body: some View {
        NavigationStack {
            Form {
                Section("8GB iPad · 실험적 로컬 실행") {
                    Text("비전문가/원본 가중치: SSD 파일 매핑\n선택된 전문가: Metal 통합 RAM 캐시")
                    Text("전체 전문가를 RAM에 올리지는 않습니다. 파일 매핑도 사용 중에는 RAM을 쓰며, iPadOS가 메모리 부족으로 앱을 종료할 수 있습니다.")
                        .font(.caption).foregroundStyle(.secondary)
                    Picker("전문가 캐시", selection: $runner.cacheMiB) {
                        Text("CPU 진단 (캐시 없음)").tag(0)
                        ForEach([256, 512, 1024, 1536], id: \.self) { Text("\($0) MiB").tag($0) }
                    }
                    Picker("문맥", selection: $runner.context) {
                        ForEach([512, 1024, 2048], id: \.self) { Text("\($0) 토큰").tag($0) }
                    }
                    Text("설정 변경은 다음 모델 로드부터 적용됩니다.").font(.caption)
                    HStack {
                        Button("GGUF 선택 / 다시 로드") { importing = true }
                        Spacer()
                        Button("메모리 해제", role: .destructive) { runner.unload() }
                    }
                }.disabled(runner.busy)
                Section("프롬프트") {
                    TextEditor(text: $runner.prompt).frame(minHeight: 100).disabled(runner.busy)
                    Stepper("출력 최대 \(runner.maxTokens) 토큰", value: $runner.maxTokens, in: 64...512, step: 64).disabled(runner.busy)
                    HStack {
                        Button("실행") { runner.generate() }.disabled(!runner.ready || runner.busy)
                        Spacer()
                        if runner.busy { ProgressView(); Button("중지") { runner.stop() } }
                    }
                }
                Section("상태") { Text(runner.status).font(.caption).textSelection(.enabled) }
                Section("응답 · 대화 기록은 다음 요청에 전달되지 않음") {
                    Text(runner.output.isEmpty ? "생성된 텍스트가 여기에 표시됩니다." : runner.output)
                        .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                }
                Section("모델 준비") {
                    Text("Qwen4-35B-A3B의 호환 GGUF 양자화 파일이 필요합니다. safetensors와 분할 GGUF는 직접 열 수 없습니다. 외장 SSD는 파일 앱에서 로컬로 내려받은 파일을 선택하세요. 비전 입력은 지원하지 않습니다.")
                        .font(.caption)
                }
            }
            .navigationTitle("iPad MoE")
            .fileImporter(isPresented: $importing, allowedContentTypes: [.data], allowsMultipleSelection: false) { result in
                switch result {
                case .success(let urls): if let url = urls.first { runner.load(url) }
                case .failure(let error): runner.status = error.localizedDescription
                }
            }
        }
    }
}
