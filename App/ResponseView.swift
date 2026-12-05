import SwiftUI
import UIKit

struct ResponseView: View {
    let output: String
    @State private var copied = ""
    private func copy(_ text: String, label: String) {
        UIPasteboard.general.string = text
        copied = label + " 복사됨"
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Button { copy(output, label: "응답 전체") } label: {
                    Label("응답 전체 복사", systemImage: "doc.on.doc")
                }.disabled(output.isEmpty)
                if !copied.isEmpty { Text(copied).font(.caption).foregroundStyle(.secondary) }
            }
            if output.isEmpty {
                Text("생성된 텍스트가 여기에 표시됩니다.").foregroundStyle(.secondary)
            }
            ForEach(ResponseContent.blocks(from: output)) { block in
                if let language = block.language {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(language.isEmpty ? "코드" : language).font(.caption).foregroundStyle(.secondary)
                            Spacer()
                            Button { copy(block.text, label: "코드") } label: {
                                Label("코드 복사", systemImage: "doc.on.doc")
                            }
                        }
                        ScrollView(.horizontal) {
                            Text(block.text).font(.system(.body, design: .monospaced))
                                .textSelection(.enabled).fixedSize(horizontal: true, vertical: false)
                        }
                    }
                    .padding(12).background(.quaternary, in: RoundedRectangle(cornerRadius: 10))
                } else {
                    Text(block.text).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .buttonStyle(.borderless)
        .onChange(of: output) { _ in copied = "" }
    }
}
