import SwiftUI

struct AudioPaperClientView: View {
    @State private var urlText = ""
    @State private var isLoading = false
    @State private var status = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            TextField("Paste PDF URL", text: $urlText)
                .textFieldStyle(.roundedBorder)
            HStack {
                Button("Make Audiobook") { Task { await makeAudiobook() } }
                    .buttonStyle(.borderedProminent)
                    .disabled(isLoading || urlText.isEmpty)
                if isLoading { ProgressView() }
            }
            Text(status).font(.caption).foregroundStyle(.secondary)
        }
        .padding()
    }

    func makeAudiobook() async {
        guard let url = URL(string: "http://localhost:8000/api/audiobook") else { return }
        isLoading = true; defer { isLoading = false }
        do {
            var req = URLRequest(url: url)
            req.httpMethod = "POST"

            // multipart/form-data with 'url' field
            let boundary = "Boundary-\(UUID().uuidString)"
            req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

            var body = Data()
            func field(_ name: String, _ value: String) {
                body.append("--\(boundary)\r\n".data(using: .utf8)!)
                body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
                body.append("\(value)\r\n".data(using: .utf8)!)
            }
            field("url", urlText)
            field("engine", "pyttsx3")
            field("language", "en")
            field("rate", "1.0")
            body.append("--\(boundary)--\r\n".data(using: .utf8)!)
            req.httpBody = body

            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                status = "Server error: \((resp as? HTTPURLResponse)?.statusCode ?? -1)"
                return
            }
            // Save audio file to Documents
            let outURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("audiobook.wav")
            try data.write(to: outURL, options: .atomic)
            status = "Saved: \(outURL.lastPathComponent)"
        } catch {
            status = "Failed: \(error.localizedDescription)"
        }
    }
}