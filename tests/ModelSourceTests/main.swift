import Foundation

let fm = FileManager.default
let folder = fm.temporaryDirectory.appendingPathComponent("분할 model-\(UUID().uuidString)")
try fm.createDirectory(at: folder, withIntermediateDirectories: true)
defer { try? fm.removeItem(at: folder) }
for name in ["model-00001-of-00002.gguf", "model-00002-of-00002.gguf", "single.gguf", ".hidden.gguf", "notes.txt"] {
    try Data().write(to: folder.appendingPathComponent(name))
}
try fm.createDirectory(at: folder.appendingPathComponent("directory.gguf"), withIntermediateDirectories: true)
let models = try ModelSource.inFolder(folder)
precondition(models.map { $0.url.lastPathComponent } == ["model-00001-of-00002.gguf", "single.gguf"])
precondition(models.allSatisfy { $0.access.url == folder })
precondition(models[0].access === models[1].access, "Folder choices must share the folder grant")
try fm.removeItem(at: folder.appendingPathComponent("model-00001-of-00002.gguf"))
try fm.removeItem(at: folder.appendingPathComponent("single.gguf"))
let orphaned = try ModelSource.inFolder(folder)
precondition(orphaned.isEmpty, "An orphaned later shard must not appear as a model")
print("Folder discovery, first-shard filtering, and shared folder scope checks passed")
