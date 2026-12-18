// Local Vision inference only. Read an image from stdin, return normalized text bounds.
import Foundation
import Vision

struct Label: Encodable {
    let text: String
    let confidence: Float
    let box: [Double]
}

let image = FileHandle.standardInput.readDataToEndOfFile()
let request = VNRecognizeTextRequest()
request.recognitionLevel = .fast
request.usesLanguageCorrection = false
request.minimumTextHeight = 0.006
let handler = VNImageRequestHandler(data: image, options: [:])
do {
    try handler.perform([request])
    let labels = (request.results ?? []).compactMap { result -> Label? in
        guard let match = result.topCandidates(1).first else { return nil }
        let rect = result.boundingBox
        return Label(text: match.string, confidence: match.confidence,
                     box: [rect.minX, 1 - rect.maxY, rect.maxX, 1 - rect.minY])
    }
    FileHandle.standardOutput.write(try JSONEncoder().encode(labels))
} catch {
    exit(1)
}
