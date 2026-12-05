import Foundation

struct ResponseBlock: Identifiable {
    let id: Int
    let text: String
    // nil = prose, empty string = code without a language label
    let language: String?
}
enum ResponseContent {
    static func blocks(from text: String) -> [ResponseBlock] {
        var blocks: [ResponseBlock] = []
        var content = ""
        var language: String?
        var marker: Character = "`"
        var fenceLength = 0
        func flush() {
            if !content.isEmpty {
                blocks.append(ResponseBlock(id: blocks.count, text: content, language: language))
                content = ""
            }
        }
        let lines = (text as NSString).components(separatedBy: "\n")
        for (index, line) in lines.enumerated() {
            let raw = String(line)
            let end = index < lines.count - 1 ? "\n" : ""
            let spaces = raw.prefix(while: { $0 == " " }).count
            let trimmed = raw.dropFirst(spaces)
            let first = trimmed.first
            if spaces <= 3, first == "`" || first == "~" {
                let length = trimmed.prefix(while: { $0 == first }).count
                let info = trimmed.dropFirst(length).trimmingCharacters(in: .whitespacesAndNewlines)
                if language == nil && length >= 3 {
                    flush(); marker = first!; fenceLength = length
                    language = info.split(whereSeparator: { $0.isWhitespace }).first.map(String.init) ?? ""
                    continue
                }
                if language != nil && first == marker && length >= fenceLength && info.isEmpty {
                    flush(); language = nil; fenceLength = 0
                    continue
                }
            }
            content += raw + end
        }
        flush() // Open fences remain copyable while generation is still streaming.
        return blocks
    }
}
