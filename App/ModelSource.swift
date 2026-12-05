import Foundation

// A folder grant covers every mmap that llama.cpp opens for a split model.
// Keep this object alive until AFTER the C++ model has been unloaded.
final class ScopedAccess: @unchecked Sendable {
    let url: URL
    private let granted: Bool
    init(_ url: URL) {
        self.url = url
        granted = url.startAccessingSecurityScopedResource()
    }
    deinit { if granted { url.stopAccessingSecurityScopedResource() } }
}
struct ModelSource: Identifiable, Sendable {
    let url: URL
    let access: ScopedAccess
    var id: String { url.absoluteString }

    static func inFolder(_ folder: URL) throws -> [ModelSource] {
        let access = ScopedAccess(folder)
        return try FileManager.default.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]
        ).filter { url in
            guard url.pathExtension == "gguf",
                  try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else { return false }
            let name = url.lastPathComponent
            // Display a split set once, under its first shard. Single-file models also work.
            let pattern = #"-([0-9]{5})-of-([0-9]{5})\.gguf$"#
            if let range = name.range(of: pattern, options: .regularExpression) {
                return name[range].hasPrefix("-00001-of-")
            }
            return true
        }.sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
            .map { ModelSource(url: $0, access: access) }
    }
}
