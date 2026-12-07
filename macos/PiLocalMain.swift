import SwiftUI

@main
struct PiLocalApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var dashboard = Dashboard()

    var body: some Scene {
        Window("Pi Local", id: "dashboard") {
            DashboardView(dashboard: dashboard, appDelegate: appDelegate)
                .environment(\.locale, dashboard.language.locale)
        }
        .windowToolbarStyle(.unified)
        .defaultSize(width: 830, height: 680)
    }
}
