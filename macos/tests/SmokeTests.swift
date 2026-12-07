import Foundation

@main
struct SmokeTests {
    @MainActor
    static func main() async throws {
        let suite = "pi-local-smoke-\(UUID().uuidString)"
        guard let preferences = UserDefaults(suiteName: suite) else {
            fatalError("Could not create isolated preferences")
        }
        defer { preferences.removePersistentDomain(forName: suite) }

        let dashboard = Dashboard(preferences: preferences, preferredLanguages: ["ja", "zh-TW", "en-US"])
        precondition(dashboard.language == .traditionalChinese)
        precondition(AppLanguage.preferred(in: ["ja"]) == .english)
        dashboard.repo = "mlx-community/example"
        dashboard.language = .english
        precondition(dashboard.repo == "mlx-community/example")
        precondition(Dashboard(preferences: preferences, preferredLanguages: ["zh-TW"]).language == .english)
        dashboard.language = .traditionalChinese
        precondition(Dashboard(preferences: preferences, preferredLanguages: ["en-US"]).language == .traditionalChinese)

        if case .invalid(let reason) = RepoValidator.validate("https://huggingface.co/datasets/org/data") {
            precondition(reason.text(in: .english).contains("dataset"))
            precondition(reason.text(in: .traditionalChinese).contains("資料集"))
        } else {
            fatalError("Expected a localized validation error")
        }
        if case .valid(let repo) = RepoValidator.validate("https://huggingface.co/org/model/tree/main") {
            precondition(repo == "org/model")
        } else {
            fatalError("Expected a normalized repository ID")
        }

        let pending = ProcessControl()
        precondition(pending.cancel())
        do {
            try pending.start(Process())
            fatalError("Canceled operation should not launch")
        } catch is CancellationError {}
        pending.finish()

        let control = ProcessControl()
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sleep")
        process.arguments = ["2"]
        try control.start(process)
        precondition(control.cancel())
        process.waitUntilExit()
        control.finish()
        precondition(process.terminationReason == .uncaughtSignal)
        precondition(!control.cancel())

        print("Desktop smoke tests passed.")
    }
}
