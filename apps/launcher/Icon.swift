import AppKit

func srgb(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1) -> NSColor {
    NSColor(srgbRed: r, green: g, blue: b, alpha: a)
}

for size in [16, 32, 128, 256, 512] {
    for scale in 1...2 {
        let pixels = size * scale
        let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        let ctx = NSGraphicsContext.current!.cgContext
        let ratio = CGFloat(pixels) / 100
        ctx.scaleBy(x: ratio, y: ratio)

        // Outer squircle tile clipped so every layer and inner rim stay razor-sharp.
        let tileRect = NSRect(x: 6, y: 6, width: 88, height: 88)
        let tile = NSBezierPath(roundedRect: tileRect, xRadius: 21, yRadius: 21)
        NSGraphicsContext.saveGraphicsState()
        tile.addClip()

        // Deep obsidian-to-warm-umber night sky gradient.
        NSGradient(starting: srgb(0.055, 0.047, 0.044),
                   ending: srgb(0.165, 0.112, 0.072))!.draw(in: tileRect, angle: 70)

        // Subtle radial amber halo behind the crescent solar disc.
        NSGradient(colorsAndLocations:
            (srgb(0.96, 0.72, 0.34, 0.38), 0.0),
            (srgb(0.84, 0.50, 0.18, 0.16), 0.45),
            (srgb(0.15, 0.10, 0.07, 0.0), 1.0))!
            .draw(fromCenter: NSPoint(x: 64, y: 67), radius: 0,
                  toCenter: NSPoint(x: 64, y: 67), radius: 34, options: [])

        // True transparent-cutout crescent sun so the ambient sky glows cleanly through.
        ctx.beginTransparencyLayer(auxiliaryInfo: nil)
        let sun = NSBezierPath(ovalIn: NSRect(x: 50, y: 53, width: 28, height: 28))
        NSGradient(starting: srgb(0.91, 0.63, 0.25),
                   ending: srgb(0.98, 0.84, 0.55))!.draw(in: sun, angle: -45)
        ctx.setBlendMode(.clear)
        let eclipse = NSBezierPath(ovalIn: NSRect(x: 44, y: 59, width: 26, height: 26))
        NSColor.black.setFill()
        eclipse.fill()
        ctx.setBlendMode(.normal)
        ctx.endTransparencyLayer()

        // Tiny crisp Eyes-of-Ibad sapphire glint star at upper left.
        let star = NSBezierPath()
        let sx: CGFloat = 27, sy: CGFloat = 72
        star.move(to: NSPoint(x: sx, y: sy + 3.4))
        star.curve(to: NSPoint(x: sx + 3.4, y: sy), controlPoint1: NSPoint(x: sx + 0.5, y: sy + 0.5), controlPoint2: NSPoint(x: sx + 0.5, y: sy + 0.5))
        star.curve(to: NSPoint(x: sx, y: sy - 3.4), controlPoint1: NSPoint(x: sx + 0.5, y: sy - 0.5), controlPoint2: NSPoint(x: sx + 0.5, y: sy - 0.5))
        star.curve(to: NSPoint(x: sx - 3.4, y: sy), controlPoint1: NSPoint(x: sx - 0.5, y: sy - 0.5), controlPoint2: NSPoint(x: sx - 0.5, y: sy - 0.5))
        star.curve(to: NSPoint(x: sx, y: sy + 3.4), controlPoint1: NSPoint(x: sx - 0.5, y: sy + 0.5), controlPoint2: NSPoint(x: sx - 0.5, y: sy + 0.5))
        srgb(0.45, 0.80, 0.98, 0.95).setFill()
        star.fill()

        // Back dune (deep copper-umber).
        let backDune = NSBezierPath()
        backDune.move(to: NSPoint(x: 4, y: 4))
        backDune.line(to: NSPoint(x: 4, y: 45))
        backDune.curve(to: NSPoint(x: 96, y: 41),
                       controlPoint1: NSPoint(x: 34, y: 60),
                       controlPoint2: NSPoint(x: 62, y: 31))
        backDune.line(to: NSPoint(x: 96, y: 4))
        backDune.close()
        srgb(0.45, 0.27, 0.12).setFill()
        backDune.fill()

        // Mid sweeping spice-gold dune + sunlit crest rim.
        let midCrest = NSBezierPath()
        midCrest.move(to: NSPoint(x: 4, y: 29))
        midCrest.curve(to: NSPoint(x: 96, y: 47),
                       controlPoint1: NSPoint(x: 38, y: 33),
                       controlPoint2: NSPoint(x: 56, y: 57))
        let midDune = midCrest.copy() as! NSBezierPath
        midDune.line(to: NSPoint(x: 96, y: 4))
        midDune.line(to: NSPoint(x: 4, y: 4))
        midDune.close()
        NSGradient(starting: srgb(0.56, 0.32, 0.13),
                   ending: srgb(0.92, 0.66, 0.30))!.draw(in: midDune, angle: 78)
        srgb(0.98, 0.83, 0.54, 0.92).setStroke()
        midCrest.lineWidth = 1.6
        midCrest.stroke()

        // Foreground shadow dune anchoring bottom-right corner.
        let fgDune = NSBezierPath()
        fgDune.move(to: NSPoint(x: 4, y: 4))
        fgDune.line(to: NSPoint(x: 4, y: 18))
        fgDune.curve(to: NSPoint(x: 96, y: 30),
                     controlPoint1: NSPoint(x: 36, y: 26),
                     controlPoint2: NSPoint(x: 64, y: 13))
        fgDune.line(to: NSPoint(x: 96, y: 4))
        fgDune.close()
        srgb(0.085, 0.068, 0.055).setFill()
        fgDune.fill()

        // Subtle warm inner bevel stroke INSIDE the clip so the outer edge stays clean.
        srgb(0.96, 0.79, 0.48, 0.28).setStroke()
        tile.lineWidth = 2.0
        tile.stroke()

        NSGraphicsContext.restoreGraphicsState()
        NSGraphicsContext.restoreGraphicsState()
        let name = "icon_\(size)x\(size)" + (scale == 2 ? "@2x" : "") + ".png"
        try rep.representation(using: .png, properties: [:])!
            .write(to: URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent(name))
    }
}
