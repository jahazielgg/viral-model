import Foundation
import AVFoundation
import Vision
import CoreImage

struct Segundo: Codable {
    var t: Int
    var texto: [String]
    var objetos: [String]
    var cambio: Double
    var luz: Double
    var db: Double
}
enum ErrorVideo: Error { case sinImagen, lectura }
let contexto = CIContext(options:[.cacheIntermediates:false])
let rgb = CGColorSpaceCreateDeviceRGB()
func volumen(_ asset: AVAsset) throws -> [Int:Double] {
    guard let track = asset.tracks(withMediaType:.audio).first else { return [:] }
    let reader = try AVAssetReader(asset:asset)
    let output = AVAssetReaderTrackOutput(track:track,outputSettings:[
        AVFormatIDKey:kAudioFormatLinearPCM, AVLinearPCMBitDepthKey:16,
        AVLinearPCMIsFloatKey:false, AVLinearPCMIsBigEndianKey:false, AVLinearPCMIsNonInterleaved:false])
    reader.add(output)
    guard reader.startReading() else { throw ErrorVideo.lectura }
    var suma = [Int:Double](), n = [Int:Int]()
    while let buffer = output.copyNextSampleBuffer() {
        let segundo = max(0,Int(CMSampleBufferGetPresentationTimeStamp(buffer).seconds))
        guard let block = CMSampleBufferGetDataBuffer(buffer) else {continue}
        var count=0
        var puntero:UnsafeMutablePointer<Int8>?
        guard CMBlockBufferGetDataPointer(block,atOffset:0,lengthAtOffsetOut:&count,totalLengthOut:nil,dataPointerOut:&puntero)==0,let p=puntero else {continue}
        let s = UnsafeRawPointer(p).assumingMemoryBound(to:Int16.self)
        var acc = 0.0
        for i in stride(from:0,to:count/2,by:8) { let v = Double(s[i])/32768; acc += v*v }
        suma[segundo,default:0] += acc
        n[segundo,default:0] += (count/2+7)/8
    }
    if reader.status == .failed {throw ErrorVideo.lectura}
    return Dictionary(uniqueKeysWithValues:suma.map{($0.key,10*log10(1e-9+$0.value/Double(max(1,n[$0.key]!))))})
}

func analizar(_ url:URL) throws -> [Segundo] {
    let asset = AVURLAsset(url:url)
    guard let track = asset.tracks(withMediaType:.video).first else {throw ErrorVideo.sinImagen}
    let db = try volumen(asset)
    let reader = try AVAssetReader(asset:asset)
    let out = AVAssetReaderTrackOutput(track:track,outputSettings:[
        kCVPixelBufferPixelFormatTypeKey as String:kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
    out.alwaysCopiesSampleData = false
    reader.add(out)
    guard reader.startReading() else {throw ErrorVideo.lectura}
    var rows = [Segundo](), prev = [Double]()
    var mosaico = [CGImage]()
    func completar() throws {
        if mosaico.isEmpty {return}
        let cols=4, w=288, h=496
        let alto = (mosaico.count+cols-1)/cols*h
        guard let lienzo=CGContext(data:nil,width:cols*w,height:alto,bitsPerComponent:8,bytesPerRow:0,space:rgb,bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue) else {throw ErrorVideo.lectura}
        for (i,cg) in mosaico.enumerated() {
            lienzo.draw(cg,in:CGRect(x:i%cols*w+9,y:alto-(i/cols+1)*h+8,width:w-18,height:h-16))
        }
        let ocr=VNRecognizeTextRequest()
        ocr.recognitionLevel = .accurate
        ocr.recognitionLanguages = ["en-US","es-ES"]
        ocr.minimumTextHeight=0.004
        try VNImageRequestHandler(cgImage:lienzo.makeImage()!).perform([ocr])
        for item in ocr.results ?? [] {
            guard let cand=item.topCandidates(1).first, cand.confidence>=0.4 else {continue}
            let x = Int(item.boundingBox.midX*Double(cols))
            let y = Int((1-item.boundingBox.midY)*Double(alto)/Double(h))
            let i = y*cols+x
            if i>=0 && i<mosaico.count {rows[rows.count-mosaico.count+i].texto.append(cand.string)}
        }
        mosaico.removeAll()
    }
    let transform = track.preferredTransform
    while let sample = out.copyNextSampleBuffer() {
        let t = Int(max(0,CMSampleBufferGetPresentationTimeStamp(sample).seconds))
        if rows.last?.t == t {continue}
        guard let buffer = CMSampleBufferGetImageBuffer(sample) else {continue}
        try autoreleasepool {
            let im = CIImage(cvPixelBuffer:buffer).transformed(by:transform)
            let factor = min(1,480/max(im.extent.width,im.extent.height))
            let vista = im.transformed(by:CGAffineTransform(scaleX:factor,y:factor))
            guard let cg = contexto.createCGImage(vista,from:vista.extent) else {throw ErrorVideo.lectura}
            mosaico.append(cg)
            let texto = [String]()
            var objetos = rows.last?.objetos ?? []
            if t<4 || t%4==0 {
                let clasif = VNClassifyImageRequest()
                try VNImageRequestHandler(cgImage:cg).perform([clasif])
                objetos = (clasif.results ?? []).prefix(6).filter{$0.confidence > 0.13}.map{$0.identifier}
            }
            CVPixelBufferLockBaseAddress(buffer,.readOnly)
            defer {CVPixelBufferUnlockBaseAddress(buffer,.readOnly)}
            let base = CVPixelBufferGetBaseAddressOfPlane(buffer,0)!.assumingMemoryBound(to:UInt8.self)
            let w = CVPixelBufferGetWidthOfPlane(buffer,0), h = CVPixelBufferGetHeightOfPlane(buffer,0)
            let strideY = CVPixelBufferGetBytesPerRowOfPlane(buffer,0)
            var puntos = [Double]()
            for y in 0..<32 {for x in 0..<18 {puntos.append(Double(base[(y*h/32)*strideY+x*w/18])/255)}}
            let cambio = zip(prev,puntos).reduce(0.0){$0+abs($1.0-$1.1)}/Double(puntos.count)
            rows.append(Segundo(t:t,texto:texto,objetos:objetos,cambio:cambio,luz:puntos.reduce(0,+)/Double(puntos.count),db:db[t] ?? -90))
            if mosaico.count==12 {try completar()}
            prev = puntos
        }
    }
    if reader.status == .failed || rows.isEmpty {throw ErrorVideo.lectura}
    try completar()
    return rows
}
let destino = URL(fileURLWithPath:CommandLine.arguments[1],isDirectory:true)
try FileManager.default.createDirectory(at:destino,withIntermediateDirectories:true)
for path in CommandLine.arguments.dropFirst(2) {
    let url = URL(fileURLWithPath:path)
    let key = url.deletingLastPathComponent().lastPathComponent
    let file = destino.appendingPathComponent(key+".json")
    if FileManager.default.fileExists(atPath:file.path) {continue}
    do {
        let rows = try analizar(url)
        try JSONEncoder().encode(rows).write(to:file,options:.atomic)
        print(key,rows.count,rows.filter{!$0.texto.isEmpty}.count)
    } catch {print("error",key,error)}
    fflush(stdout)
}
