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
                    // Selection menus, system overlays and other temporary inactive states
                    // must not cancel a running generation.
                    if newPhase == .background { runner.stop(reason: .background) }
                }
                .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                    runner.stop(reason: .memoryPressure)
                }
                .onChange(of: runner.busy) { busy in
                    UIApplication.shared.isIdleTimerDisabled = busy
                }
        }
    }
}
struct ContentView: View {
    @ObservedObject var runner: Runner
    @State private var importing = false
    @State private var importingFolder = false
    var body: some View {
        NavigationStack {
            Form {
                Section("8GB iPad · 실험적 로컬 실행") {
                    Text("비전문가/원본 가중치: SSD 파일 매핑\n선택된 전문가: Metal 통합 RAM 캐시")
                    Text("불러온 연산 장치: \(runner.executionBackend)").font(.caption)
                    Text("Neural Engine(NPU)은 현재 GGUF 엔진에서 지원하지 않습니다.")
                        .font(.caption).foregroundStyle(.secondary)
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
                        Button("단일 GGUF") { importingFolder = false; importing = true }
                        Button("분할 GGUF 폴더") { importingFolder = true; importing = true }
                        Spacer()
                        Button("메모리 해제", role: .destructive) { runner.unload() }
                    }
                }.disabled(runner.busy)
                Section("프롬프트") {
                    TextEditor(text: $runner.prompt).frame(minHeight: 100).disabled(runner.busy)
                    Toggle("출력 토큰 제한 없음", isOn: $runner.unlimitedOutput).disabled(runner.busy)
                    if runner.unlimitedOutput {
                        Text("종료 토큰 또는 중지 요청까지 생성합니다. 문맥이 차면 원래 프롬프트와 최근 출력으로 재계산하므로 오래된 출력의 내용은 잊을 수 있습니다. 긴 출력은 메모리 사용량을 늘립니다.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Stepper("출력 최대 \(runner.maxTokens) 토큰", value: $runner.maxTokens, in: 64...Int(Int32.max) - 64, step: 64).disabled(runner.busy)
                    }
                    HStack {
                        Button("실행") { runner.generate() }
                            .buttonStyle(.borderedProminent)
                            .disabled(!runner.ready || runner.busy)
                        Spacer()
                        if runner.busy {
                            ProgressView()
                            Button("중지") { runner.stop() }
                                .buttonStyle(.bordered).tint(.red)
                                .accessibilityIdentifier("stopGeneration")
                        }
                    }
                }
                Section("상태") { Text(runner.status).font(.caption).textSelection(.enabled) }
                Section("응답 · 대화 기록은 다음 요청에 전달되지 않음") {
                    ResponseView(output: runner.output)
                }
                Section("모델 준비") {
                    Text("Qwen4-35B-A3B의 호환 GGUF 양자화 파일이 필요합니다. 분할 GGUF는 모든 조각을 같은 폴더에 넣고 ‘분할 GGUF 폴더’로 여세요. 첫 조각을 자동으로 찾습니다. 여러 모델이 있으면 목록에서 선택하세요. 파일명은 바꾸지 마세요. safetensors는 지원하지 않습니다. 외장 SSD의 파일은 먼저 로컬로 내려받으세요. 비전 입력은 지원하지 않습니다.")
                        .font(.caption)
                }
            }
            // Explicit styles keep Form from routing an entire row's taps to buttons.
            .buttonStyle(.borderless)
            .navigationTitle("iPad MoE")
            .sheet(isPresented: $runner.choosingModel, onDismiss: { runner.dismissModelPicker() }) {
                NavigationStack {
                    List(runner.folderModels) { model in
                        Button(model.url.lastPathComponent) { runner.load(model) }
                    }
                    .navigationTitle("모델 선택")
                    .toolbar { Button("취소") { runner.dismissModelPicker() } }
                }
            }
            .fileImporter(isPresented: $importing, allowedContentTypes: importingFolder ? [.folder] : [.data], allowsMultipleSelection: false) { result in
                switch result {
                case .success(let urls):
                    if let url = urls.first {
                        if importingFolder { runner.chooseFolder(url) } else { runner.load(url) }
                    }
                case .failure(let error): runner.status = error.localizedDescription
                }
            }
        }
    }
}
