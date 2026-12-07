import AppKit
import Darwin
import SwiftUI

enum AppLanguage: String, CaseIterable, Identifiable {
    case traditionalChinese = "zh-Hant"
    case english = "en"

    var id: String { rawValue }
    var name: String { self == .english ? "English" : "繁體中文" }
    var locale: Locale { Locale(identifier: rawValue) }

    static func preferred(in languages: [String]) -> Self {
        for identifier in languages {
            switch Locale(identifier: identifier).language.languageCode?.identifier {
            case "zh": return .traditionalChinese
            case "en": return .english
            default: continue
            }
        }
        return .english
    }
}

struct AppCopy: Sendable {
    let zh: String
    let en: String

    init(_ zh: String, _ en: String) {
        self.zh = zh
        self.en = en
    }

    func text(in language: AppLanguage) -> String {
        language == .english ? en : zh
    }
}

enum ModelAction {
    static let download = AppCopy("下載模型", "Download model")
    static let remove = AppCopy("移除模型", "Remove model")
    static let discard = AppCopy("清除下載檔案", "Delete download files")
    static let stop = AppCopy("停止伺服器", "Stop server")
    static let status = AppCopy("檢查伺服器狀態", "Check server status")
    static let sync = AppCopy("同步至 Pi", "Sync to Pi")
    static let runtime = AppCopy("更新執行環境", "Update runtime")
    static let doctor = AppCopy("環境診斷", "Run diagnostics")
    static let setup = AppCopy("準備環境", "Set up runtime")
    static let activate = AppCopy("啟用新版", "Activate update")
    static let start = AppCopy("載入模型", "Load model")
    static let update = AppCopy("檢查更新", "Check for updates")
    static let rollback = AppCopy("回復上一版本", "Restore previous version")
    static let updateAll = AppCopy("檢查全部更新", "Check all updates")
    static let config = AppCopy("更新模型設定", "Save model settings")
}

enum AuxiliaryAction {
    case start(String), stop, status, doctor
    case remove(ModelInfo, purge: Bool)

    var title: AppCopy {
        switch self {
        case .start: ModelAction.start
        case .stop: ModelAction.stop
        case .status: ModelAction.status
        case .doctor: ModelAction.doctor
        case .remove: ModelAction.remove
        }
    }

    var arguments: [String] {
        switch self {
        case .start(let alias): ["start", "--", alias]
        case .stop: ["stop"]
        case .status: ["status"]
        case .doctor: ["doctor"]
        case .remove(let model, let purge): purge ? ["rm", "--purge-model-cache", "--", model.alias] : ["rm", "--", model.alias]
        }
    }

    var changesRegistry: Bool {
        switch self {
        case .start, .stop, .remove: true
        case .status, .doctor: false
        }
    }
}

struct AuxiliaryResult {
    let message: AppCopy
    var details = ""
    var failed = false
}

struct ModelInfo: Decodable, Identifiable, Sendable {
    let alias: String
    let repo: String
    let revision: String
    let hasUpdate: Bool
    let canRollback: Bool
    let contextWindow: Int?
    let maxTokens: Int?
    let vision: Bool?
    let reasoning: Bool?
    let sizeBytes: Int64?
    var id: String { alias }
}

struct DesktopState: Decodable, Sendable {
    let pid: Int?
    let activeAlias: String?
    let port: Int?
    let endpoint: String?
    let hasPython: Bool
    let hasUv: Bool
    let hasPi: Bool?
    let models: [ModelInfo]
    let download: DownloadProgress?
}

struct CommandResult: Sendable {
    let succeeded: Bool
    let output: Data
    var text: String {
        String(decoding: output, as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: false)
            .filter { !$0.hasPrefix(DownloadEvent.prefix) }
            .joined(separator: "\n")
    }
}

struct DownloadEvent: Decodable, Sendable {
    static let prefix = "PI_LOCAL_PROGRESS="
    enum Kind: String, Decodable, Sendable { case start, files, bytes, finished }
    let kind: Kind
    let repo: String
    let done: Int64?
    let total: Int64?
}

enum StreamOutput: Sendable {
    case progress(DownloadEvent)
    case logLine(String)
}

struct ProgressDecoder {
    private var pending = Data()

    mutating func feed(_ chunk: Data) -> [StreamOutput] {
        pending.append(chunk)
        var outputs: [StreamOutput] = []
        while let newline = pending.firstIndex(of: 10) {
            let line = pending[..<newline]
            let prefix = DownloadEvent.prefix.utf8
            if line.starts(with: prefix) {
                if let event = try? JSONDecoder().decode(DownloadEvent.self, from: line.dropFirst(prefix.count)) {
                    outputs.append(.progress(event))
                }
            } else {
                let text = String(decoding: line, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty { outputs.append(.logLine(text)) }
            }
            pending.removeSubrange(...newline)
        }
        // Progress events are short; bound memory even for unterminated console output.
        if pending.count > 16384 { pending.removeAll() }
        return outputs
    }
}

final class ProcessControl: @unchecked Sendable {
    private let lock = NSLock()
    private var pid: pid_t?
    private var finished = false
    private var cancelRequested = false

    func start(_ process: Process) throws {
        try lock.withLock {
            if cancelRequested { throw CancellationError() }
            try process.run()
            pid = process.processIdentifier
        }
    }

    func finish() {
        lock.withLock {
            pid = nil
            finished = true
        }
    }

    func cancel() -> Bool {
        lock.withLock {
            guard !finished else { return false }
            guard let pid else {
                cancelRequested = true
                return true
            }
            // Foundation starts Process in its own group. Check that before
            // signalling, so the Python downloader is stopped along with Rust.
            guard pid > 1, getpgid(pid) == pid else { return false }
            return kill(-pid, SIGTERM) == 0
        }
    }
}

struct DownloadFiles: Decodable, Sendable {
    let done: Int64
    let total: Int64
}

struct DownloadProgress: Decodable, Sendable {
    let repo: String
    var files: DownloadFiles?
    var bytes: Int64 = 0
    var totalBytes: Int64?
    var started = false
    var finished = false
    var allowsServerActions: Bool?
    var controlSocket: String?
    var paused: Bool?
    var cancelling: Bool?
}

enum DownloadControlAction: String {
    case pause, resume, cancel

    var title: AppCopy {
        switch self {
        case .pause: AppCopy("暫停下載", "Pause Download")
        case .resume: AppCopy("繼續下載", "Resume Download")
        case .cancel: AppCopy("取消下載", "Cancel Download")
        }
    }
}

enum RepoValidator {
    enum ValidationResult {
        case empty
        case valid(repoID: String)
        case invalid(reason: AppCopy)
    }

    static func validate(_ raw: String) -> ValidationResult {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .empty }

        let repoCandidate: String
        let lower = trimmed.lowercased()
        if lower.hasPrefix("https://") || lower.hasPrefix("http://") {
            let afterScheme = trimmed.components(separatedBy: "://").dropFirst().joined(separator: "://")
            let withoutFrag = afterScheme.split(separator: "#", omittingEmptySubsequences: false).first.map(String.init) ?? afterScheme
            let withoutQuery = withoutFrag.split(separator: "?", omittingEmptySubsequences: false).first.map(String.init) ?? withoutFrag
            let slashParts = withoutQuery.split(separator: "/", omittingEmptySubsequences: false)
            guard let hostPart = slashParts.first else {
                return .invalid(reason: AppCopy("請貼上 Hugging Face 模型網址（https://huggingface.co/組織/模型）。", "Paste a Hugging Face model URL (https://huggingface.co/org/model)."))
            }
            let host = hostPart.lowercased()
            guard host == "huggingface.co" || host == "www.huggingface.co" else {
                return .invalid(reason: AppCopy("僅支援 huggingface.co 的網址，或直接輸入「組織／模型」。", "Use a huggingface.co URL or enter org/model."))
            }
            let segments = slashParts.dropFirst().filter { !$0.isEmpty }.map(String.init)
            if let first = segments.first?.lowercased() {
                if first == "datasets" || first == "spaces" {
                    return .invalid(reason: AppCopy("這是資料集或 Space 網址，請輸入模型儲存庫（組織／模型）。", "This is a dataset or Space URL. Enter a model repository (org/model)."))
                }
                if ["models", "docs", "tasks", "settings", "organizations", "posts", "papers", "collections"].contains(first) {
                    return .invalid(reason: AppCopy("請貼上特定模型的網址（組織／模型）。", "Paste the URL of a specific model (org/model)."))
                }
            }
            if segments.count == 2 {
                repoCandidate = "\(segments[0])/\(segments[1])"
            } else if segments.count == 4, segments[2].lowercased() == "tree" {
                repoCandidate = "\(segments[0])/\(segments[1])"
            } else if segments.count >= 3, ["blob", "resolve", "raw"].contains(segments[2].lowercased()) {
                return .invalid(reason: AppCopy("請貼上模型首頁的網址（組織／模型），不要貼單一檔案的網址。", "Paste the model's main URL (org/model), not a file URL."))
            } else {
                return .invalid(reason: AppCopy("請輸入「組織／模型」或模型首頁的網址，不是子目錄或檔案網址。", "Enter org/model or the model's main URL, not a folder or file URL."))
            }
        } else {
            repoCandidate = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        }

        let parts = repoCandidate.split(separator: "/", omittingEmptySubsequences: false)
        let validChars = repoCandidate.range(of: "^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", options: .regularExpression) != nil
        guard parts.count == 2,
              validChars,
              !repoCandidate.contains("--"),
              !repoCandidate.contains(".."),
              !parts.contains(where: { $0 == "." || $0 == ".." }) else {
            return .invalid(reason: AppCopy("請輸入有效的「組織／模型」名稱（例如 mlx-community/Qwen2.5-Coder-7B-4bit）。", "Enter a valid org/model name, such as mlx-community/Qwen2.5-Coder-7B-4bit."))
        }
        return .valid(repoID: repoCandidate)
    }

    static func isValidAlias(_ alias: String) -> Bool {
        alias.range(of: "^[A-Za-z0-9][A-Za-z0-9_-]*$", options: .regularExpression) != nil
    }

    static func defaultAlias(for repo: String) -> String {
        let tail = repo.split(separator: "/").last.map(String.init) ?? repo
        return String(tail.lowercased().map { ch in
            if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_") {
                return ch
            }
            return "-"
        })
    }
}

enum TriStateChoice: String, CaseIterable, Identifiable {
    case auto
    case enabled
    case disabled
    var id: String { rawValue }
}

/// Run the bundled CLI directly (no shell). Keep draining the pipe so a long
/// download cannot block on console output, but only retain the latest lines.
enum Backend {
    static func run(
        _ arguments: [String],
        enableProgress: Bool = false,
        control: ProcessControl? = nil,
        stream: (@Sendable (StreamOutput) async -> Void)? = nil
    ) async throws -> CommandResult {
        try await Task.detached(priority: .utility) {
            guard let binary = Bundle.main.url(forAuxiliaryExecutable: "pi-local") else {
                throw CocoaError(.fileNoSuchFile)
            }
            let process = Process()
            let pipe = Pipe()
            var env = ProcessInfo.processInfo.environment
            let home = FileManager.default.homeDirectoryForCurrentUser.path
            env["PATH"] = [
                "\(home)/.local/bin",
                "\(home)/.cargo/bin",
                "\(home)/.pi/agent/bin",
                "/opt/homebrew/bin",
                "/usr/local/bin",
                env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin",
            ]
            .filter { !$0.isEmpty }
            .joined(separator: ":")
            env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            if enableProgress { env["PI_LOCAL_DESKTOP_PROGRESS"] = "1" }
            process.environment = env
            process.executableURL = binary
            process.arguments = arguments
            process.standardInput = FileHandle.nullDevice
            process.standardOutput = pipe
            process.standardError = pipe
            defer {
                control?.finish()
                try? pipe.fileHandleForReading.close()
            }
            if let control { try control.start(process) } else { try process.run() }
            try pipe.fileHandleForWriting.close()
            var output = Data()
            var decoder = ProgressDecoder()
            // availableData delivers partial writes immediately on a pipe.
            while case let chunk = pipe.fileHandleForReading.availableData, !chunk.isEmpty {
                if let stream {
                    for item in decoder.feed(chunk) { await stream(item) }
                }
                output.append(chunk)
                // State JSON must be decoded intact; only command logs are bounded.
                if arguments != ["desktop-state"], output.count > 24000 {
                    output.removeFirst(output.count - 24000)
                }
            }
            control?.finish()
            process.waitUntilExit()
            return CommandResult(succeeded: process.terminationStatus == 0, output: output)
        }.value
    }
}

@MainActor
final class Dashboard: ObservableObject {
    private static let languageKey = "interfaceLanguage"

    private let preferences: UserDefaults
    @Published var language: AppLanguage {
        didSet { preferences.set(language.rawValue, forKey: Self.languageKey) }
    }
    @Published private(set) var state: DesktopState?
    @Published private(set) var running: AppCopy?
    @Published private(set) var message: AppCopy?
    @Published private(set) var details = ""
    @Published var showDetails = false
    @Published private(set) var failed = false
    @Published private(set) var connectionError = false
    @Published private(set) var download: DownloadProgress?
    @Published private(set) var liveLine: String?
    @Published private(set) var elapsedSeconds = 0
    @Published private(set) var cancelling = false
    @Published private(set) var canCancelRunning = false
    @Published private(set) var downloadControlBusy = false
    @Published private(set) var interruptedRepos: Set<String>
    @Published private(set) var auxiliaryRunning: AppCopy?
    @Published private(set) var auxiliaryResult: AuxiliaryResult?
    @Published var showAuxiliaryDetails = false

    @Published var showDiscard = false
    @Published var discardRepo: String?
    @Published var showDownload = false
    @Published var showRemove = false
    @Published var showConfig = false
    @Published var selectedModel: ModelInfo?

    // Download form state
    @Published var repo = ""
    @Published var alias = ""
    @Published var showAdvancedDownload = false
    @Published var pullContextPreset = 0
    @Published var pullVision: TriStateChoice = .auto
    @Published var pullReasoning: TriStateChoice = .auto

    // Model settings sheet state
    @Published var configModel: ModelInfo?
    @Published var editContext = "16384"
    @Published var editMaxTokens = "4096"
    @Published var editVision = false
    @Published var editReasoning = false

    private var processControl: ProcessControl?
    private var timerTask: Task<Void, Never>?
    private(set) var operationTask: Task<Void, Never>?
    private var revision = 0
    private var refreshing = false

    var externalDownload: DownloadProgress? {
        running == nil && !connectionError ? state?.download : nil
    }

    var visibleDownload: DownloadProgress? { download ?? externalDownload }

    var downloadControlStatus: DownloadProgress? {
        guard let live = state?.download, live.repo == visibleDownload?.repo else { return nil }
        return live
    }

    var downloadPaused: Bool { downloadControlStatus?.paused == true }
    var downloadCancelling: Bool { cancelling || downloadControlStatus?.cancelling == true }
    var canSendDownloadControl: Bool {
        downloadControlStatus?.controlSocket != nil && !downloadControlBusy && !downloadCancelling
    }

    var canRunDiagnostics: Bool { state != nil && !connectionError && auxiliaryRunning == nil }

    var canControlServer: Bool {
        guard canRunDiagnostics else { return false }
        if let externalDownload { return externalDownload.allowsServerActions == true }
        if running == nil { return true }
        return canCancelRunning && !cancelling && download?.started == true && download?.finished != true
    }

    var canChangeModels: Bool { canRunDiagnostics && running == nil && externalDownload == nil }

    func canRemoveModel(_ model: ModelInfo) -> Bool {
        guard canControlServer else { return false }
        return visibleDownload?.repo.caseInsensitiveCompare(model.repo) != .orderedSame
    }

    init(preferences: UserDefaults = .standard, preferredLanguages: [String] = Locale.preferredLanguages) {
        self.preferences = preferences
        language = preferences.string(forKey: Self.languageKey).flatMap(AppLanguage.init(rawValue:))
            ?? AppLanguage.preferred(in: preferredLanguages)
        interruptedRepos = Set(preferences.stringArray(forKey: "interruptedRepos") ?? [])
    }

    func refresh() async {
        guard !refreshing, running == nil || canCancelRunning else { return }
        refreshing = true
        defer { refreshing = false }
        await readState()
    }

    private func readState() async {
        revision += 1
        let requestRevision = revision
        do {
            let result = try await Backend.run(["desktop-state"])
            guard requestRevision == revision else { return }
            guard result.succeeded else {
                connectionError = true
                details = result.text
                showDetails = true
                return
            }
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            state = try decoder.decode(DesktopState.self, from: result.output)
            connectionError = false
        } catch {
            guard requestRevision == revision else { return }
            connectionError = true
            details = error.localizedDescription
            showDetails = true
        }
    }

    private func handleStream(_ item: StreamOutput) {
        guard !cancelling else { return }
        switch item {
        case .logLine(let line):
            liveLine = line
        case .progress(let event):
            report(event)
        }
    }

    private func report(_ event: DownloadEvent) {
        if event.kind == .start {
            var next = DownloadProgress(repo: event.repo)
            next.started = true
            if let total = event.total, total > 0 {
                next.totalBytes = total
            } else if let existing = download, existing.repo == event.repo {
                next.totalBytes = existing.totalBytes
            }
            download = next
        }
        guard var item = download, item.repo == event.repo else { return }
        switch event.kind {
        case .start:
            break
        case .files:
            if let done = event.done, let total = event.total, total > 0 {
                item.files = DownloadFiles(done: min(max(0, done), total), total: total)
            }
        case .bytes:
            item.bytes = max(item.bytes, event.done ?? 0)
            if let total = event.total, total > 0 { item.totalBytes = total }
        case .finished:
            if let files = item.files { item.files = DownloadFiles(done: files.total, total: files.total) }
            if let total = item.totalBytes { item.bytes = max(item.bytes, total) }
            item.finished = true
        }
        download = item
    }

    @discardableResult
    func cancelRunning() -> Bool {
        guard canCancelRunning, download?.finished != true else { return false }
        if cancelling { return true }
        guard processControl?.cancel() == true else { return false }
        cancelling = true
        return true
    }

    func requestDownloadControl(_ action: DownloadControlAction) {
        guard let item = visibleDownload, !item.finished, !downloadControlBusy, !downloadCancelling else { return }
        let ownsDownload = download != nil && canCancelRunning
        guard let socket = downloadControlStatus?.controlSocket else {
            if action == .cancel && ownsDownload { cancelRunning() }
            return
        }
        downloadControlBusy = true
        if ownsDownload && action == .cancel { cancelling = true }

        Task {
            do {
                let result = try await Backend.run(["desktop-download-control", action.rawValue, "--", socket])
                guard result.succeeded else {
                    throw DownloadControlFailure(details: result.text.trimmingCharacters(in: .whitespacesAndNewlines))
                }
                if !ownsDownload, action == .cancel {
                    interruptedRepos.remove(item.repo)
                    preferences.set(interruptedRepos.sorted(), forKey: "interruptedRepos")
                }
                await readState()
            } catch {
                if ownsDownload && action == .cancel { cancelling = false }
                auxiliaryResult = AuxiliaryResult(
                    message: AppCopy("無法\(action.title.zh)，下載狀態可能已變更。", "Could not complete “\(action.title.en)”. The download may have changed."),
                    details: error.localizedDescription,
                    failed: true
                )
                showAuxiliaryDetails = false
                await readState()
            }
            downloadControlBusy = false
        }
    }

    func resetDownloadForm() {
        repo = ""
        alias = ""
        showAdvancedDownload = false
        pullContextPreset = 0
        pullVision = .auto
        pullReasoning = .auto
    }

    func openConfig(for model: ModelInfo) {
        configModel = model
        editContext = String(model.contextWindow ?? 16384)
        editMaxTokens = String(model.maxTokens ?? 4096)
        editVision = model.vision ?? false
        editReasoning = model.reasoning ?? false
        showConfig = true
    }

    func copyRunCommand(for alias: String) {
        let command = "pi-local run \(alias)"
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(command, forType: .string)
        showAuxiliaryDetails = false
        auxiliaryResult = AuxiliaryResult(message: AppCopy(
            "已複製指令：\(command)（可在終端機貼上執行，或在 Pi 輸入 /model 選擇 \(alias)）",
            "Copied \(command). Paste it into Terminal, or choose \(alias) with /model in Pi."
        ))
    }

    func resumeDownload(_ targetRepo: String) {
        let defaultName = RepoValidator.defaultAlias(for: targetRepo)
        let collision = state?.models.contains { $0.alias == defaultName } ?? false
        if collision || !RepoValidator.isValidAlias(defaultName) {
            resetDownloadForm()
            repo = targetRepo
            showDownload = true
        } else {
            perform(ModelAction.download, ["pull", "--", targetRepo])
        }
    }

    private func friendlyFailureMessage(title: AppCopy, details: String) -> AppCopy {
        let reason: AppCopy
        if details.contains("HTTP 401") {
            reason = AppCopy("請先執行 hf auth login 或設定 HF_TOKEN（HTTP 401）。", "Sign in with hf auth login or set HF_TOKEN (HTTP 401).")
        } else if details.contains("HTTP 403") {
            reason = AppCopy("請先在 Hugging Face 取得模型授權，然後執行 hf auth login（HTTP 403）。", "Request or accept access on Hugging Face, then run hf auth login (HTTP 403).")
        } else if details.contains("HTTP 404") {
            reason = AppCopy("找不到模型儲存庫，請確認名稱和存取權限（HTTP 404）。", "Model repository not found. Check its name and your access (HTTP 404).")
        } else if details.contains("GGUF") {
            reason = AppCopy("此儲存庫使用 GGUF 格式；目前僅支援 MLX / safetensors 模型。", "This repository uses GGUF; the runtime supports only MLX / safetensors models.")
        } else if details.contains("port is already in use") {
            reason = AppCopy("連接埠已被佔用。", "The port is already in use.")
        } else if details.contains("Another pi-local operation is in progress") {
            reason = AppCopy("已有另一個 pi-local 操作正在進行，請稍候再試。", "Another pi-local operation is in progress. Try again shortly.")
        } else {
            reason = AppCopy("請查看詳細資訊。", "See the details for more information.")
        }
        return AppCopy("\(title.zh)失敗。\(reason.zh)", "Could not complete “\(title.en)”. \(reason.en)")
    }

    func dismissAuxiliaryResult() {
        auxiliaryResult = nil
        showAuxiliaryDetails = false
    }

    func performAuxiliary(_ action: AuxiliaryAction) {
        if case .remove(let model, _) = action {
            guard canRemoveModel(model) else { return }
        } else {
            guard action.changesRegistry ? canControlServer : canRunDiagnostics else { return }
        }
        if action.changesRegistry { revision += 1 }
        let title = action.title
        auxiliaryRunning = title
        auxiliaryResult = nil
        showAuxiliaryDetails = false

        Task {
            let output: String
            let succeeded: Bool
            do {
                let result = try await Backend.run(action.arguments)
                output = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
                succeeded = result.succeeded
            } catch {
                output = error.localizedDescription
                succeeded = false
            }
            if action.changesRegistry { await readState() }
            if succeeded, case .remove(let model, true) = action {
                interruptedRepos.remove(model.repo)
                preferences.set(interruptedRepos.sorted(), forKey: "interruptedRepos")
            }
            auxiliaryResult = AuxiliaryResult(
                message: succeeded ? AppCopy("\(title.zh)完成。", "“\(title.en)” completed.")
                    : friendlyFailureMessage(title: title, details: output),
                details: output,
                failed: !succeeded
            )
            showAuxiliaryDetails = !output.isEmpty && (!succeeded || !action.changesRegistry)
            auxiliaryRunning = nil
        }
    }

    func perform(_ title: AppCopy, _ arguments: [String]) {
        guard canChangeModels else { return }
        revision += 1
        let priorPending = Set((state?.models ?? []).filter(\.hasUpdate).map(\.alias))
        let verb = arguments.first ?? ""
        let isPull = verb == "pull"
        let isModelUpdate = verb == "update" && !arguments.contains("--no-models")
        let enableProgress = isPull || isModelUpdate
        let cancellable = isPull || isModelUpdate

        running = title
        message = nil
        details = ""
        showDetails = false
        failed = false
        liveLine = nil
        elapsedSeconds = 0
        cancelling = false
        canCancelRunning = cancellable
        download = isPull ? arguments.last.map { DownloadProgress(repo: $0) } : nil

        let control = ProcessControl()
        processControl = control
        let repoToClear: String? = switch verb {
        case "pull", "desktop-clear-download": arguments.last
        default: nil
        }

        timerTask?.cancel()
        timerTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                if !Task.isCancelled { elapsedSeconds += 1 }
            }
        }

        operationTask = Task {
            do {
                let result = try await Backend.run(
                    arguments,
                    enableProgress: enableProgress,
                    control: control
                ) { item in
                    await self.handleStream(item)
                }
                failed = !result.succeeded
                details = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            } catch {
                failed = true
                details = error.localizedDescription
            }

            timerTask?.cancel()
            timerTask = nil
            let interrupted = failed && (cancelling || details.contains("Download cancelled"))
            let cleanupFailed = interrupted && details.contains("cache cleanup failed")
            let activeRepo = download?.repo ?? (isPull ? arguments.last : nil)
            download = nil
            processControl = nil
            canCancelRunning = false
            liveLine = nil

            await readState()

            if interrupted {
                if isPull, let activeRepo {
                    if cleanupFailed { interruptedRepos.insert(activeRepo) }
                    else { interruptedRepos.remove(activeRepo) }
                }
                message = cleanupFailed
                    ? AppCopy("下載已取消，但部分檔案未能清除。", "Download canceled, but some partial files couldn't be cleaned up.")
                    : AppCopy("下載已取消，未完成的檔案已清理。", "Download canceled and partial files cleaned up.")
                failed = cleanupFailed
                showDetails = cleanupFailed
            } else if failed {
                message = friendlyFailureMessage(title: title, details: details)
                showDetails = !details.isEmpty
            } else {
                if let repoToClear { interruptedRepos.remove(repoToClear) }
                message = AppCopy("\(title.zh)完成。", "“\(title.en)” completed.")
                if isModelUpdate {
                    let currentPending = Set((state?.models ?? []).filter(\.hasUpdate).map(\.alias))
                    if !currentPending.subtracting(priorPending).isEmpty {
                        message = AppCopy("已下載新版本，請選擇「啟用新版」測試並切換。", "Update downloaded. Choose Activate Update to test and switch versions.")
                    } else if details.hasSuffix("All checked models are up to date.") {
                        message = AppCopy("檢查完成，目前已是最新版本。", "Your models are up to date.")
                    }
                }
                showDetails = (verb == "status" || verb == "doctor") && !details.isEmpty
            }

            preferences.set(interruptedRepos.sorted(), forKey: "interruptedRepos")
            cancelling = false
            running = nil
            operationTask = nil
        }
    }
}

private struct DownloadControlFailure: LocalizedError {
    let details: String
    var errorDescription: String? { details }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var dashboard: Dashboard?
    var reopenWindow: (() -> Void)?

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag { reopenWindow?() }
        return true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let dashboard, let running = dashboard.auxiliaryRunning ?? dashboard.running else { return .terminateNow }
        let language = dashboard.language
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = AppCopy("要結束 Pi Local 嗎？", "Quit Pi Local?").text(in: language)
        alert.informativeText = AppCopy(
            "「\(running.zh)」仍在進行，請等操作完成再結束。",
            "“\(running.en)” is still in progress. Wait for it to finish before quitting."
        ).text(in: language)
        if dashboard.auxiliaryRunning == nil, dashboard.canCancelRunning, dashboard.download?.finished != true {
            alert.informativeText = AppCopy(
                "「\(running.zh)」仍在進行。取消會清除本次未完成的下載檔案。",
                "“\(running.en)” is still in progress. Canceling cleans up this download's partial files."
            ).text(in: language)
            alert.addButton(withTitle: AppCopy("繼續執行", "Keep Running").text(in: language))
            alert.addButton(withTitle: AppCopy("中斷並結束", "Cancel and Quit").text(in: language))
            if alert.runModal() == .alertSecondButtonReturn {
                if dashboard.running == nil { return .terminateNow }
                if dashboard.cancelRunning(), let operation = dashboard.operationTask {
                    Task {
                        await operation.value
                        sender.reply(toApplicationShouldTerminate: true)
                    }
                    return .terminateLater
                }
            }
        } else {
            alert.addButton(withTitle: AppCopy("好", "OK").text(in: language))
            alert.runModal()
        }
        return .terminateCancel
    }
}

struct DashboardView: View {
    @ObservedObject var dashboard: Dashboard
    let appDelegate: AppDelegate
    @Environment(\.openWindow) private var openWindow

    private var disabled: Bool {
        !dashboard.canChangeModels
    }

    private func t(_ zh: String, _ en: String) -> String {
        t(AppCopy(zh, en))
    }

    private func t(_ copy: AppCopy) -> String { copy.text(in: dashboard.language) }
    private var cancelLabel: String { t("取消", "Cancel") }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                hero
                if dashboard.visibleDownload == nil,
                   dashboard.running != nil || dashboard.message != nil || dashboard.connectionError {
                    feedback
                        .padding(16)
                        .modifier(CardSurface())
                }
                if dashboard.auxiliaryRunning != nil || dashboard.auxiliaryResult != nil {
                    auxiliaryFeedback
                        .padding(16)
                        .modifier(CardSurface())
                }
                if let state = dashboard.state {
                    server(state)
                    if !state.hasPython { setup(state) }
                    library(state)
                    interruptedDownloads(state)
                } else if !dashboard.connectionError {
                    ProgressView(t("正在讀取模型清單…", "Loading models…"))
                        .frame(maxWidth: .infinity)
                        .padding(24)
                }
            }
            .padding(28)
            .frame(maxWidth: 940)
            .frame(maxWidth: .infinity)
        }
        .safeAreaInset(edge: .top, spacing: 0) {
            if let progress = dashboard.visibleDownload {
                downloadBanner(progress, external: dashboard.externalDownload != nil)
                    .padding(14)
                    .modifier(CardSurface())
                    .padding(.horizontal, 28)
                    .padding(.top, 10)
                    .padding(.bottom, 8)
                    .frame(maxWidth: 940)
                    .frame(maxWidth: .infinity)
                    .background(Color(nsColor: .windowBackgroundColor))
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .frame(minWidth: 620, minHeight: 460)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Menu {
                    Picker(t("介面語言", "Interface Language"), selection: $dashboard.language) {
                        ForEach(AppLanguage.allCases) { language in
                            Text(language.name).tag(language)
                        }
                    }
                    .pickerStyle(.inline)
                } label: {
                    Label(dashboard.language.name, systemImage: "globe")
                }
                .help(t("切換介面語言", "Change interface language"))
            }
        }
        .onAppear {
            appDelegate.dashboard = dashboard
            appDelegate.reopenWindow = { openWindow(id: "dashboard") }
        }
        .sheet(isPresented: $dashboard.showDownload) { downloadSheet }
        .sheet(isPresented: $dashboard.showConfig) { configSheet }
        .confirmationDialog(
            t("移除模型？", "Remove model?"),
            isPresented: $dashboard.showRemove,
            titleVisibility: .visible,
            presenting: dashboard.selectedModel
        ) { model in
            if isShared(model) {
                Button(t("只移除註冊", "Unregister Only"), role: .destructive) {
                    dashboard.performAuxiliary(.remove(model, purge: false))
                }
                .disabled(!dashboard.canRemoveModel(model))
            } else {
                Button(t("移除並刪除快取檔案", "Remove and Delete Cached Files"), role: .destructive) {
                    dashboard.performAuxiliary(.remove(model, purge: true))
                }
                .disabled(!dashboard.canRemoveModel(model))
                Button(t("只移除註冊（保留快取檔案）", "Unregister and Keep Cached Files")) {
                    dashboard.performAuxiliary(.remove(model, purge: false))
                }
                .disabled(!dashboard.canRemoveModel(model))
            }
            Button(cancelLabel, role: .cancel) { }
        } message: { model in
            if isShared(model) {
                Text(t("其他別名也使用同一個儲存庫。移除「\(model.alias)」不會刪除共用檔案。", "Other aliases use this repository. Unregistering “\(model.alias)” won't delete shared files."))
            } else {
                Text(t("刪除快取會清除所有版本和未完成的下載。如果其他 App 也使用此模型，可以保留快取檔案。", "Deleting the cache removes all versions and partial downloads. Keep the cached files if another app uses this model."))
            }
        }
        .alert(t("刪除下載檔案？", "Delete download files?"), isPresented: $dashboard.showDiscard, presenting: dashboard.discardRepo) { repo in
            Button(t("刪除檔案", "Delete Files"), role: .destructive) {
                dashboard.perform(ModelAction.discard, ["desktop-clear-download", "--", repo])
            }
            .disabled(disabled)
            Button(t("保留檔案", "Keep Files"), role: .cancel) { }
        } message: { repo in
            Text(t("會刪除「\(repo)」在 Hugging Face 快取中的所有版本和未完成的下載。其他 App 可能需要重新下載此模型。", "This removes all versions and partial downloads of “\(repo)” from the Hugging Face cache. Other apps may need to download the model again."))
        }
        .task {
            while !Task.isCancelled {
                await dashboard.refresh()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    private var hero: some View {
        HStack(spacing: 16) {
            symbolTile("cpu", tint: .accentColor, size: 54)
            VStack(alignment: .leading, spacing: 5) {
                Text(t("本機模型管理", "Local Models"))
                    .font(.largeTitle.weight(.semibold))
                    .accessibilityAddTraits(.isHeader)
                Text(t("管理 Mac 上的 MLX 模型，並同步至 Pi。", "Manage MLX models on your Mac and sync them to Pi."))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            Button {
                dashboard.resetDownloadForm()
                dashboard.showDownload = true
            } label: {
                Label(t("下載模型…", "Download Model…"), systemImage: "plus")
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .fixedSize()
            .disabled(disabled || (dashboard.state?.hasUv != true && dashboard.state?.hasPython != true))
        }
        .padding(.vertical, 6)
    }

    private func symbolTile(_ name: String, tint: Color, size: CGFloat = 32) -> some View {
        Image(systemName: name)
            .font(.system(size: size * 0.44, weight: .semibold))
            .foregroundStyle(tint)
            .frame(width: size, height: size)
            .background(tint.opacity(0.12), in: RoundedRectangle(cornerRadius: size * 0.27, style: .continuous))
            .accessibilityHidden(true)
    }

    private func sectionTitle(_ title: String, icon: String) -> some View {
        Label(title, systemImage: icon)
            .font(.headline)
            .accessibilityAddTraits(.isHeader)
    }

    private func server(_ state: DesktopState) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionTitle(t("模型伺服器", "Model Server"), icon: "server.rack")
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 10) {
                    let online = state.pid != nil
                    symbolTile(online ? "bolt.fill" : "moon", tint: online ? .green : .secondary)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(online ? (state.activeAlias ?? t("執行中", "Running")) : t("已停止", "Stopped"))
                            .font(.body.weight(.medium))
                            .textSelection(.enabled)
                        if let port = state.port {
                            Text("127.0.0.1:\(port)")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .textSelection(.enabled)
                        }
                    }
                    Spacer(minLength: 8)
                    if let active = state.activeAlias, online {
                        Button(t("複製 Pi 指令", "Copy Pi Command")) { dashboard.copyRunCommand(for: active) }
                    }
                    Button(t("停止伺服器", "Stop Server")) { dashboard.performAuxiliary(.stop) }
                        .disabled(!online || !dashboard.canControlServer)
                    Menu {
                        Button(t("檢查伺服器狀態", "Check Server Status")) { dashboard.performAuxiliary(.status) }
                            .disabled(!dashboard.canRunDiagnostics)
                        Button(t("同步模型至 Pi", "Sync Models to Pi")) { dashboard.perform(ModelAction.sync, ["sync"]) }
                            .disabled(disabled)
                        Button(online ? t("更新執行環境（請先停止伺服器）", "Update Runtime (Stop Server First)") : t("更新執行環境 (mlx-vlm)", "Update Runtime (mlx-vlm)")) {
                            dashboard.perform(ModelAction.runtime, ["update", "--runtime", "--no-models"])
                        }
                        .disabled(online || disabled)
                        Divider()
                        Button(t("環境診斷", "Run Diagnostics")) { dashboard.performAuxiliary(.doctor) }
                            .disabled(!dashboard.canRunDiagnostics)
                    } label: {
                        Image(systemName: "ellipsis.circle")
                    }
                    .menuIndicator(.hidden)
                    .fixedSize()
                    .accessibilityLabel(t("伺服器操作", "Server Actions"))
                    .help(t("伺服器操作", "Server Actions"))
                }
                if let active = state.activeAlias, state.pid != nil {
                    Divider()
                    Text(t("在 Pi 輸入 /model 選擇 \(active)。關閉視窗不會停止伺服器。", "Choose \(active) with /model in Pi. Closing this window leaves the server running."))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(14)
            .modifier(CardSurface())
        }
    }

    private func setup(_ state: DesktopState) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionTitle(t("首次設定", "Get Started"), icon: "gearshape")
            VStack(alignment: .leading, spacing: 10) {
                if state.hasUv {
                    Text(t("首次設定 MLX 執行環境需要網路，可能需要 1–3 分鐘。", "Setting up the MLX runtime requires an internet connection and may take 1–3 minutes."))
                    Button(t("準備環境", "Set Up Runtime")) { dashboard.perform(ModelAction.setup, ["init"]) }
                        .disabled(disabled)
                } else {
                    Text(t("尚未找到 uv。安裝後，App 會自動重新檢查。", "uv wasn't found. The app will check for it again after installation."))
                    Link(t("開啟 uv 安裝說明", "Open uv Installation Guide"), destination: URL(string: "https://docs.astral.sh/uv/getting-started/installation/")!)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(14)
            .modifier(CardSurface())
        }
    }

    private func formatCompactBytes(_ bytes: Int64) -> String {
        bytes.formatted(.byteCount(style: .file).locale(dashboard.language.locale))
    }

    private func formatContext(_ tokens: Int) -> String {
        let value = tokens >= 1024 && tokens % 1024 == 0 ? "\(tokens / 1024)K" : "\(tokens)"
        return t("\(value) 上下文", "\(value) context")
    }

    private func modelMetadataLine(_ model: ModelInfo) -> String {
        var parts = ["\(model.repo) · \(model.revision)"]
        if let size = model.sizeBytes, size > 0 { parts.append(formatCompactBytes(size)) }
        if let ctx = model.contextWindow { parts.append(formatContext(ctx)) }
        return parts.joined(separator: " · ")
    }

    @ViewBuilder
    private func badge(_ title: String) -> some View {
        Text(title)
            .font(.caption2)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Color.secondary.opacity(0.14), in: Capsule())
            .foregroundStyle(.secondary)
    }

    private func library(_ state: DesktopState) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                sectionTitle(t("模型資料庫", "Model Library"), icon: "square.stack.3d.up")
                badge(state.models.count.formatted(.number.locale(dashboard.language.locale)))
                Spacer()
                if !state.models.isEmpty {
                    Button { dashboard.perform(ModelAction.updateAll, ["update"]) } label: {
                        Label(t("檢查全部更新", "Check All Updates"), systemImage: "arrow.clockwise")
                    }
                    .disabled(disabled)
                }
            }
            if state.models.isEmpty {
                VStack(spacing: 8) {
                    symbolTile("shippingbox", tint: .secondary, size: 46)
                    Text(t("還沒有模型", "No Models Yet")).font(.headline)
                    Text(t("選擇「下載模型…」，從 Hugging Face 加入 MLX 模型。", "Choose Download Model to add an MLX model from Hugging Face."))
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity)
                .padding(24)
                .modifier(CardSurface())
            } else {
                VStack(spacing: 0) {
                    ForEach(state.models) { model in
                        modelRow(model, loaded: state.pid != nil && state.activeAlias == model.alias)
                        if model.id != state.models.last?.id { Divider().padding(.leading, 58) }
                    }
                }
                .modifier(CardSurface())
            }
        }
    }

    private func modelRow(_ model: ModelInfo, loaded: Bool) -> some View {
        HStack(spacing: 12) {
            symbolTile(loaded ? "checkmark" : "shippingbox", tint: loaded ? .green : .accentColor)
            VStack(alignment: .leading, spacing: 5) {
                Text(model.alias).font(.headline).textSelection(.enabled)
                Text(modelMetadataLine(model))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                if model.vision == true || model.reasoning == true || model.hasUpdate || loaded {
                    HStack(spacing: 5) {
                        if loaded { badge(t("已載入", "Loaded")) }
                        if model.vision == true { badge(t("圖片", "Vision")) }
                        if model.reasoning == true { badge(t("推理", "Reasoning")) }
                        if model.hasUpdate { badge(t("新版已下載", "Update Ready")) }
                    }
                }
            }
            Spacer(minLength: 4)
            if !loaded {
                Button(t("載入", "Load")) { dashboard.performAuxiliary(.start(model.alias)) }
                    .disabled(!dashboard.canControlServer)
                    .fixedSize()
            }
            if model.hasUpdate {
                Button(t("啟用新版", "Activate Update")) { dashboard.perform(ModelAction.activate, ["activate", model.alias]) }
                    .disabled(disabled)
                    .fixedSize()
            }
            Menu {
                Button(t("複製 Pi 啟動指令", "Copy Pi Command")) { dashboard.copyRunCommand(for: model.alias) }
                Button(t("模型設定…", "Model Settings…")) { dashboard.openConfig(for: model) }
                Divider()
                Button(t("檢查更新", "Check for Updates")) { dashboard.perform(ModelAction.update, ["update", model.alias]) }
                    .disabled(disabled)
                Button(t("回復上一版本", "Restore Previous Version")) { dashboard.perform(ModelAction.rollback, ["rollback", model.alias]) }
                    .disabled(disabled || !model.canRollback)
                Divider()
                Button(t("移除…", "Remove…"), role: .destructive) {
                    dashboard.selectedModel = model
                    dashboard.showRemove = true
                }
                .disabled(!dashboard.canRemoveModel(model))
            } label: {
                Image(systemName: "ellipsis.circle")
            }
            .menuIndicator(.hidden)
            .fixedSize()
            .accessibilityLabel(t("\(model.alias) 的操作", "Actions for \(model.alias)"))
            .help(t("模型操作", "Model Actions"))
        }
        .padding(14)
    }

    private func isShared(_ model: ModelInfo) -> Bool {
        dashboard.state?.models.contains {
            $0.alias != model.alias && $0.repo.caseInsensitiveCompare(model.repo) == .orderedSame
        } ?? false
    }

    @ViewBuilder
    private func interruptedDownloads(_ state: DesktopState) -> some View {
        let repos = dashboard.interruptedRepos.sorted().filter { repo in
            !state.models.contains { $0.repo.caseInsensitiveCompare(repo) == .orderedSame }
        }
        if !repos.isEmpty {
            VStack(alignment: .leading, spacing: 12) {
                sectionTitle(t("未完成的下載", "Interrupted Downloads"), icon: "arrow.down.circle")
                VStack(alignment: .leading, spacing: 10) {
                    Text(t("未完成的檔案已保留，可繼續下載或刪除。", "Partial files are kept. Resume the download or delete its files."))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    ForEach(repos, id: \.self) { repo in
                        HStack(spacing: 10) {
                            Text(repo).textSelection(.enabled)
                            Spacer()
                            Button(t("繼續下載", "Resume")) { dashboard.resumeDownload(repo) }
                            Button(t("刪除檔案…", "Delete Files…")) {
                                dashboard.discardRepo = repo
                                dashboard.showDiscard = true
                            }
                        }
                    }
                }
                .padding(14)
                .modifier(CardSurface())
                .disabled(disabled)
            }
        }
    }

    private var elapsedLabel: String {
        let seconds = dashboard.elapsedSeconds
        return seconds >= 3 ? t("（\(seconds) 秒）", " (\(seconds)s)") : ""
    }

    private func downloadBanner(_ item: DownloadProgress, external: Bool) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                let title = if dashboard.downloadCancelling {
                    t("正在取消下載…", "Canceling download…")
                } else if dashboard.downloadPaused {
                    t("下載已暫停：\(item.repo)", "Download paused: \(item.repo)")
                } else if item.finished {
                    t("正在整理模型設定…", "Finishing model setup…")
                } else if item.started {
                    t("正在下載：\(item.repo)", "Downloading \(item.repo)")
                } else {
                    t("正在準備下載：\(item.repo)", "Preparing to download \(item.repo)")
                }
                Label(title + (external ? "" : elapsedLabel), systemImage: "arrow.down.circle")
                    .font(.headline)
                    .lineLimit(2)
                Spacer()
                if !item.finished {
                    let toggle: DownloadControlAction = dashboard.downloadPaused ? .resume : .pause
                    Button(t(dashboard.downloadPaused ? "繼續" : "暫停", dashboard.downloadPaused ? "Resume" : "Pause")) {
                        dashboard.requestDownloadControl(toggle)
                    }
                    .disabled(!dashboard.canSendDownloadControl)
                    .fixedSize()
                    .accessibilityLabel(t(toggle.title))
                    Button(t("取消", "Cancel")) { dashboard.requestDownloadControl(.cancel) }
                        .disabled(dashboard.downloadControlBusy || dashboard.downloadCancelling ||
                                  (!dashboard.canSendDownloadControl && (external || !dashboard.canCancelRunning)))
                        .fixedSize()
                        .accessibilityLabel(t(DownloadControlAction.cancel.title))
                        .help(t("取消並清理未完成的下載檔案", "Cancel and clean up this download's partial files"))
                }
            }
            if let totalBytes = item.totalBytes, totalBytes > 0, item.bytes > 0 {
                let displayTotal = max(totalBytes, item.bytes)
                let pct = Double(item.bytes) / Double(displayTotal)
                let amounts = "\(formatCompactBytes(item.bytes)) / \(formatCompactBytes(displayTotal))"
                ProgressView(value: pct) {
                    HStack {
                        Text(t("已下載 \(amounts)", "Downloaded \(amounts)"))
                        Spacer()
                        Text((pct * 100).rounded(.down) / 100, format: .percent.precision(.fractionLength(0)))
                            .monospacedDigit().foregroundStyle(.secondary)
                    }
                }
            } else if let files = item.files, files.total > 0 {
                ProgressView(value: Double(files.done), total: Double(files.total)) {
                    Text(t("檔案進度：\(files.done) / \(files.total)", "Files: \(files.done) / \(files.total)"))
                }
            } else {
                ProgressView(value: dashboard.downloadPaused ? 0.0 : nil)
                    .progressViewStyle(.linear)
                    .accessibilityLabel(t("等待下載進度", "Waiting for download progress"))
                if item.bytes > 0 {
                    let size = formatCompactBytes(item.bytes)
                    Text(t("已下載 \(size)", "Downloaded \(size)"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else if let totalBytes = item.totalBytes, totalBytes > 0 {
                    let size = formatCompactBytes(totalBytes)
                    Text(t("預計總大小：\(size)", "Estimated size: \(size)"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            if external, dashboard.downloadControlStatus?.controlSocket == nil, !item.finished {
                Text(t("外部下載尚未開放控制。若是由舊版啟動，請回原處取消。", "External controls are unavailable. Cancel downloads started with an older version at their source."))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else if !dashboard.downloadPaused, item.files == nil, item.bytes == 0, let line = dashboard.liveLine {
                Text(line).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
    }

    private var auxiliaryFeedback: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let running = dashboard.auxiliaryRunning {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(t("正在\(running.zh)…", "\(running.en)…"))
                }
            } else if let result = dashboard.auxiliaryResult {
                HStack {
                    Label(t(result.message), systemImage: result.failed ? "exclamationmark.triangle" : "checkmark.circle")
                        .foregroundStyle(result.failed ? Color.red : Color.secondary)
                    Spacer()
                    Button { dashboard.dismissAuxiliaryResult() } label: {
                        Image(systemName: "xmark.circle.fill")
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .accessibilityLabel(t("關閉通知", "Dismiss Message"))
                }
                if !result.details.isEmpty {
                    commandDetails(result.details, expanded: $dashboard.showAuxiliaryDetails)
                }
            }
        }
    }

    private func commandDetails(_ details: String, expanded: Binding<Bool>) -> some View {
        DisclosureGroup(t("詳細資訊", "Details"), isExpanded: expanded) {
            ScrollView {
                Text(details)
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(6)
            }
            .frame(maxHeight: 200)
        }
    }

    private var feedback: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let running = dashboard.running {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(dashboard.cancelling ? t("正在取消…", "Canceling…") : t("正在\(running.zh)…", "\(running.en)…") + elapsedLabel)
                    Spacer()
                    if dashboard.canCancelRunning {
                        Button(cancelLabel) { dashboard.cancelRunning() }.disabled(dashboard.cancelling)
                    }
                }
                if let line = dashboard.liveLine {
                    Text(line).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            } else if dashboard.connectionError {
                Label(t("無法讀取本機模型設定。", "Couldn't read the local model configuration."), systemImage: "exclamationmark.triangle").foregroundStyle(.red)
                Button(t("重試", "Try Again")) { Task { await dashboard.refresh() } }
            } else if let message = dashboard.message {
                Label(t(message), systemImage: dashboard.failed ? "exclamationmark.triangle" : "checkmark.circle")
                    .foregroundStyle(dashboard.failed ? Color.red : Color.secondary)
            }
            if !dashboard.details.isEmpty, dashboard.running == nil {
                commandDetails(dashboard.details, expanded: $dashboard.showDetails)
            }
        }
    }

    private var downloadSheet: some View {
        let validation = RepoValidator.validate(dashboard.repo)
        let validRepoID: String? = if case .valid(let id) = validation { id } else { nil }
        let repoError: AppCopy? = if case .invalid(let reason) = validation { reason } else { nil }

        let modelAlias = dashboard.alias.trimmingCharacters(in: .whitespacesAndNewlines)
        let derivedAlias = validRepoID.map(RepoValidator.defaultAlias(for:)) ?? ""
        let effectiveAlias = modelAlias.isEmpty ? derivedAlias : modelAlias
        let validAliasFormat = effectiveAlias.isEmpty || RepoValidator.isValidAlias(effectiveAlias)
        let aliasExists = !effectiveAlias.isEmpty
            && (dashboard.state?.models.contains { $0.alias == effectiveAlias } ?? false)
        let repoAlreadyRegistered = validRepoID.map { repoID in
            dashboard.state?.models.contains { $0.repo.caseInsensitiveCompare(repoID) == .orderedSame } ?? false
        } ?? false

        return VStack(alignment: .leading, spacing: 14) {
            sheetHeader(t("下載模型", "Download Model"), icon: "arrow.down", subtitle: t(
                "貼上 Hugging Face 模型網址，或輸入 MLX 模型名稱（組織／模型）。",
                "Paste a Hugging Face model URL or enter an MLX model name (org/model)."
            ))
            Divider()

            labeledField(t("Hugging Face 模型", "Hugging Face Model"), text: $dashboard.repo, placeholder: "mlx-community/Qwen2.5-Coder-7B-4bit")
            if let repoError {
                Text(t(repoError)).font(.caption).foregroundStyle(.red)
            } else if repoAlreadyRegistered, !aliasExists {
                Text(t("此儲存庫已在清單中，將共用本機快取。", "This repository is already in your library and will share the local cache."))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            labeledField(
                t("別名", "Alias"),
                text: $dashboard.alias,
                placeholder: RepoValidator.isValidAlias(derivedAlias) ? derivedAlias : "my-model"
            )
            if modelAlias.isEmpty, !validAliasFormat {
                Text(t("這個模型名稱無法作為預設別名，請輸入自訂別名。", "This model name can't be used as a default alias. Enter a custom alias."))
                    .font(.caption)
                    .foregroundStyle(.red)
            } else if !validAliasFormat {
                Text(t("別名須以英文字母或數字開頭，只能包含英數字、連字號和底線。", "Start the alias with an ASCII letter or digit. Use only letters, digits, hyphens, and underscores."))
                    .font(.caption)
                    .foregroundStyle(.red)
            } else if aliasExists {
                Text(t("別名「\(effectiveAlias)」已存在。請輸入其他別名，或對現有模型檢查更新。", "“\(effectiveAlias)” already exists. Choose another alias or check the existing model for updates."))
                    .font(.caption)
                    .foregroundStyle(.red)
            } else if modelAlias.isEmpty, !derivedAlias.isEmpty {
                Text(t("預設別名：\(derivedAlias)", "Default alias: \(derivedAlias)"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            DisclosureGroup(t("進階設定", "Advanced Settings"), isExpanded: $dashboard.showAdvancedDownload) {
                Form {
                    Picker(t("上下文長度", "Context Window"), selection: $dashboard.pullContextPreset) {
                        Text(t("自動偵測（最高 32K）", "Automatic (Up to 32K)")).tag(0)
                        ForEach([8192, 16384, 32768, 65536, 131072], id: \.self) { value in
                            Text(value, format: .number).tag(value)
                        }
                    }
                    capabilityPicker(t("圖片輸入", "Vision"), selection: $dashboard.pullVision)
                    capabilityPicker(t("推理模式", "Reasoning"), selection: $dashboard.pullReasoning)
                }
                .padding(.top, 8)
            }

            Divider()
            HStack {
                Spacer()
                Button(cancelLabel) { dashboard.showDownload = false }
                    .keyboardShortcut(.cancelAction)
                Button(t("下載", "Download")) {
                    guard let repoID = validRepoID else { return }
                    var arguments = ["pull"]
                    if !modelAlias.isEmpty { arguments += ["--alias", modelAlias] }
                    if dashboard.pullContextPreset > 0 {
                        arguments += ["--context", String(dashboard.pullContextPreset)]
                    }
                    switch dashboard.pullVision {
                    case .auto: break
                    case .enabled: arguments.append("--vision")
                    case .disabled: arguments.append("--no-vision")
                    }
                    switch dashboard.pullReasoning {
                    case .auto: break
                    case .enabled: arguments.append("--reasoning")
                    case .disabled: arguments.append("--no-reasoning")
                    }
                    dashboard.resetDownloadForm()
                    dashboard.showDownload = false
                    dashboard.perform(ModelAction.download, arguments + ["--", repoID])
                }
                .keyboardShortcut(.defaultAction)
                .disabled(validRepoID == nil || !validAliasFormat || aliasExists || disabled)
            }
        }
        .padding(24)
        .frame(width: 500)
    }

    private func labeledField(_ title: String, text: Binding<String>, placeholder: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title).font(.subheadline.weight(.medium)).accessibilityHidden(true)
            TextField(title, text: text, prompt: Text(placeholder))
                .textFieldStyle(.roundedBorder)
        }
    }

    private func capabilityPicker(_ title: String, selection: Binding<TriStateChoice>) -> some View {
        Picker(title, selection: selection) {
            Text(t("自動偵測", "Automatic")).tag(TriStateChoice.auto)
            Text(t("啟用", "On")).tag(TriStateChoice.enabled)
            Text(t("停用", "Off")).tag(TriStateChoice.disabled)
        }
    }

    private func sheetHeader(_ title: String, icon: String, subtitle: String) -> some View {
        HStack(spacing: 12) {
            symbolTile(icon, tint: .accentColor, size: 44)
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.title2.weight(.semibold)).accessibilityAddTraits(.isHeader)
                Text(subtitle).foregroundStyle(.secondary)
            }
        }
    }

    private var configSheet: some View {
        let ctxValue = Int(dashboard.editContext.trimmingCharacters(in: .whitespaces))
        let maxValue = Int(dashboard.editMaxTokens.trimmingCharacters(in: .whitespaces))
        let validNumbers = if let ctx = ctxValue, let maxTok = maxValue {
            ctx >= 512 && maxTok >= 1 && maxTok <= ctx
        } else {
            false
        }

        let modelAlias = dashboard.configModel?.alias ?? ""
        return VStack(alignment: .leading, spacing: 14) {
            sheetHeader(t("模型設定", "Model Settings"), icon: "slider.horizontal.3", subtitle: modelAlias)
            Divider()
            Form {
                TextField(t("上下文長度", "Context Window"), text: $dashboard.editContext, prompt: Text("16384"))
                TextField(t("最大輸出 Token 數", "Maximum Output Tokens"), text: $dashboard.editMaxTokens, prompt: Text("4096"))
                Toggle(t("支援圖片輸入", "Image Input"), isOn: $dashboard.editVision)
                Toggle(t("支援推理強度設定", "Reasoning Controls"), isOn: $dashboard.editReasoning)
            }
            if !validNumbers {
                Text(t("上下文長度至少為 512，最大輸出 Token 數須介於 1 和上下文長度之間。", "The context window must be at least 512. Output tokens must be between 1 and the context window."))
                    .font(.caption)
                    .foregroundStyle(.red)
            }
            if let model = dashboard.configModel, dashboard.state?.activeAlias == model.alias {
                Text(t("此模型正在執行。請先停止伺服器，再載入模型，才會套用新的 Token 上限。", "This model is running. Stop the server and load the model again to apply new token limits."))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            if dashboard.visibleDownload != nil {
                Text(t("下載期間可以查看設定，下載完成後即可儲存。", "You can review settings during a download and save them once it finishes."))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Divider()
            HStack {
                Spacer()
                Button(cancelLabel) { dashboard.showConfig = false }
                    .keyboardShortcut(.cancelAction)
                Button(t("儲存", "Save")) {
                    guard let model = dashboard.configModel,
                          let ctx = ctxValue, let maxTok = maxValue else { return }
                    dashboard.showConfig = false
                    dashboard.perform(
                        ModelAction.config,
                        [
                            "config",
                            model.alias,
                            "--context", String(ctx),
                            "--max-tokens", String(maxTok),
                            "--vision", dashboard.editVision ? "true" : "false",
                            "--reasoning", dashboard.editReasoning ? "true" : "false",
                        ]
                    )
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!validNumbers || disabled)
            }
        }
        .padding(24)
        .frame(width: 470)
    }
}

private struct CardSurface: ViewModifier {
    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        content
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(nsColor: .controlBackgroundColor), in: shape)
            .overlay { shape.strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5).allowsHitTesting(false) }
    }
}
