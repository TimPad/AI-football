// Local OCR of tiled, enlarged shirt crops. Do not infer identity from a single read.
import Foundation
import Vision
import ImageIO

func readSheet(_ path: String) throws {
    let source = URL(fileURLWithPath: path)
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    request.recognitionLanguages = ["en-US"]
    request.minimumTextHeight = 0.012
    let handler = VNImageRequestHandler(url: source, options: [:])
    try handler.perform([request])
    for result in request.results ?? [] {
        guard let candidate = result.topCandidates(1).first else {continue}
        let word = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard word.range(of: "^[0-9]{1,2}$", options: .regularExpression) != nil else {continue}
        let box = result.boundingBox
        print([source.lastPathComponent, word, String(candidate.confidence),
               String(Double(box.midX)), String(Double(1 - box.midY)), String(Double(box.width)),
               String(Double(box.height))].joined(separator: "\t"))
    }
}
for path in CommandLine.arguments.dropFirst() {
    try autoreleasepool { try readSheet(path) }
}
