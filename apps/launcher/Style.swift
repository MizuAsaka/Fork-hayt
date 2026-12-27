import SwiftUI

// macOS 27's SwiftUI SDK declares an attached @State macro backed by SwiftUIMacros,
// which Xcode ships but Command Line Tools omit. Aliasing SwiftUI.State resolves to
// the underlying @propertyWrapper directly so Hayt.app builds with CLT alone (no Xcode).
typealias ViewState<Value> = SwiftUI.State<Value>

// Arrakis Obsidian & Spice Gold palette.
let spice = Color(red: 0.91, green: 0.65, blue: 0.29)
let spiceGlow = Color(red: 0.96, green: 0.79, blue: 0.48)
let copper = Color(red: 0.72, green: 0.43, blue: 0.16)
let ibad = Color(red: 0.35, green: 0.72, blue: 0.94)
let obsidian = Color(red: 0.045, green: 0.041, blue: 0.039)
let basalt = Color(red: 0.084, green: 0.075, blue: 0.068)
let basaltRaised = Color(red: 0.115, green: 0.102, blue: 0.092)

struct Panel<Content: View>: View {
    @ViewBuilder var content: () -> Content
    var body: some View {
        VStack(alignment: .leading, spacing: 14, content: content)
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(basalt, in: RoundedRectangle(cornerRadius: 14))
            .overlay(
                RoundedRectangle(cornerRadius: 14)
                    .stroke(
                        LinearGradient(
                            colors: [.white.opacity(0.10), .white.opacity(0.03)],
                            startPoint: .top, endPoint: .bottom
                        ),
                        lineWidth: 1
                    )
            )
            .shadow(color: .black.opacity(0.24), radius: 10, x: 0, y: 4)
    }
}

struct Primary: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.headline.weight(.semibold))
            .foregroundStyle(obsidian)
            .padding(.horizontal, 22)
            .frame(height: 40)
            .background(
                LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom),
                in: Capsule()
            )
            .overlay(Capsule().stroke(.white.opacity(0.22), lineWidth: 1))
            .shadow(color: spice.opacity(configuration.isPressed ? 0.10 : 0.22), radius: 12, x: 0, y: 4)
            .opacity(configuration.isPressed ? 0.86 : 1)
            .scaleEffect(configuration.isPressed ? 0.985 : 1.0)
    }
}

struct SecondaryCapsule: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.subheadline.weight(.medium))
            .foregroundStyle(.white.opacity(0.90))
            .padding(.horizontal, 16)
            .frame(height: 40)
            .background(basaltRaised.opacity(configuration.isPressed ? 0.95 : 0.85), in: Capsule())
            .overlay(Capsule().stroke(.white.opacity(0.14), lineWidth: 1))
            .scaleEffect(configuration.isPressed ? 0.985 : 1.0)
    }
}

struct TelemetryChip: View {
    let text: String
    var icon: String? = nil
    var tint: Color = .white.opacity(0.80)

    var body: some View {
        HStack(spacing: 5) {
            if let icon {
                Image(systemName: icon).font(.caption2.weight(.semibold))
            }
            Text(text).font(.caption.weight(.medium))
        }
        .foregroundStyle(tint)
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(basaltRaised, in: Capsule())
        .overlay(Capsule().stroke(tint.opacity(0.26), lineWidth: 1))
    }
}

// Crisp sidebar brand mark matching the Hayt app icon.
struct HaytMark: View {
    var size: CGFloat = 28
    var body: some View {
        Canvas { ctx, s in
            let w = s.width, h = s.height
            let rect = CGRect(x: 0.5, y: 0.5, width: w - 1, height: h - 1)
            let tile = Path(roundedRect: rect, cornerRadius: w * 0.24)
            ctx.fill(tile, with: .linearGradient(
                Gradient(colors: [Color(red: 0.16, green: 0.11, blue: 0.07), Color(red: 0.06, green: 0.05, blue: 0.045)]),
                startPoint: CGPoint(x: w, y: 0), endPoint: CGPoint(x: 0, y: h)
            ))
            ctx.drawLayer { layer in
                layer.clip(to: tile)
                // True transparent-cutout crescent sun.
                layer.drawLayer { sunLayer in
                    let sunR = w * 0.16
                    let sunCenter = CGPoint(x: w * 0.67, y: h * 0.31)
                    sunLayer.fill(
                        Path(ellipseIn: CGRect(x: sunCenter.x - sunR, y: sunCenter.y - sunR, width: sunR * 2, height: sunR * 2)),
                        with: .linearGradient(Gradient(colors: [spiceGlow, spice]), startPoint: CGPoint(x: sunCenter.x, y: sunCenter.y - sunR), endPoint: CGPoint(x: sunCenter.x, y: sunCenter.y + sunR))
                    )
                    sunLayer.blendMode = .destinationOut
                    let cutR = sunR * 0.92
                    sunLayer.fill(
                        Path(ellipseIn: CGRect(x: sunCenter.x - cutR - w * 0.055, y: sunCenter.y - cutR - h * 0.05, width: cutR * 2, height: cutR * 2)),
                        with: .color(.black)
                    )
                }
                // Sweeping dune crest
                var dune = Path()
                dune.move(to: CGPoint(x: 0, y: h * 0.72))
                dune.addCurve(to: CGPoint(x: w, y: h * 0.56), control1: CGPoint(x: w * 0.38, y: h * 0.68), control2: CGPoint(x: w * 0.56, y: h * 0.44))
                var fillDune = dune
                fillDune.addLine(to: CGPoint(x: w, y: h))
                fillDune.addLine(to: CGPoint(x: 0, y: h))
                fillDune.closeSubpath()
                layer.fill(fillDune, with: .linearGradient(Gradient(colors: [spice, copper]), startPoint: CGPoint(x: w * 0.65, y: h * 0.5), endPoint: CGPoint(x: w * 0.3, y: h)))
                layer.stroke(dune, with: .color(spiceGlow.opacity(0.9)), lineWidth: max(1, w * 0.045))
            }
            ctx.stroke(tile, with: .color(spiceGlow.opacity(0.32)), lineWidth: 1)
        }
        .frame(width: size, height: size)
    }
}

// Cinematic Arrakis desert twilight panorama for the Play hero card.
struct DunesHorizon: View {
    var body: some View {
        Canvas { ctx, size in
            let w = size.width, h = size.height
            let sun = CGPoint(x: w * 0.80, y: h * 0.36)

            // Twilight obsidian-to-amber sky.
            ctx.fill(
                Path(CGRect(origin: .zero, size: size)),
                with: .linearGradient(
                    Gradient(colors: [
                        obsidian,
                        Color(red: 0.095, green: 0.068, blue: 0.050),
                        Color(red: 0.19, green: 0.12, blue: 0.065),
                    ]),
                    startPoint: CGPoint(x: 0, y: 0),
                    endPoint: CGPoint(x: w, y: h)
                )
            )

            // Deterministic starlight specks across the upper-right sky.
            let stars: [(Double, Double, Double, Double)] = [
                (0.56, 0.14, 1.4, 0.55), (0.62, 0.23, 1.1, 0.35), (0.68, 0.11, 1.8, 0.65),
                (0.73, 0.19, 1.0, 0.30), (0.88, 0.15, 1.5, 0.60), (0.93, 0.26, 1.2, 0.40),
                (0.51, 0.28, 1.0, 0.25), (0.95, 0.10, 1.3, 0.45), (0.85, 0.08, 1.0, 0.30),
            ]
            for (sx, sy, r, a) in stars {
                let p = CGRect(x: w * sx, y: h * sy, width: r, height: r)
                let starColor = sx == 0.68 ? ibad.opacity(0.85) : spiceGlow.opacity(a)
                ctx.fill(Path(ellipseIn: p), with: .color(starColor))
            }

            // Radiant spice halo behind the eclipsed sun.
            ctx.fill(
                Path(CGRect(origin: .zero, size: size)),
                with: .radialGradient(
                    Gradient(colors: [
                        spiceGlow.opacity(0.46),
                        spice.opacity(0.24),
                        copper.opacity(0.10),
                        .clear,
                    ]),
                    center: sun, startRadius: 6, endRadius: w * 0.44
                )
            )

            // True transparent-cutout crescent Arrakis solar disc.
            ctx.drawLayer { sunLayer in
                let r: CGFloat = min(h * 0.25, 42)
                sunLayer.fill(
                    Path(ellipseIn: CGRect(x: sun.x - r, y: sun.y - r, width: r * 2, height: r * 2)),
                    with: .linearGradient(
                        Gradient(colors: [spiceGlow, spice]),
                        startPoint: CGPoint(x: sun.x, y: sun.y - r),
                        endPoint: CGPoint(x: sun.x, y: sun.y + r)
                    )
                )
                sunLayer.blendMode = .destinationOut
                let cr = r * 0.92
                sunLayer.fill(
                    Path(ellipseIn: CGRect(x: sun.x - cr - r * 0.36, y: sun.y - cr - r * 0.26, width: cr * 2, height: cr * 2)),
                    with: .color(.black)
                )
            }

            // Back dune (deep burnished copper).
            var crest1 = Path()
            crest1.move(to: CGPoint(x: 0, y: h * 0.66))
            crest1.addCurve(to: CGPoint(x: w, y: h * 0.60),
                            control1: CGPoint(x: w * 0.36, y: h * 0.44),
                            control2: CGPoint(x: w * 0.68, y: h * 0.78))
            var dune1 = crest1
            dune1.addLine(to: CGPoint(x: w, y: h))
            dune1.addLine(to: CGPoint(x: 0, y: h))
            dune1.closeSubpath()
            ctx.fill(dune1, with: .linearGradient(
                Gradient(colors: [copper.opacity(0.68), Color(red: 0.16, green: 0.10, blue: 0.06)]),
                startPoint: CGPoint(x: w * 0.7, y: h * 0.55), endPoint: CGPoint(x: w * 0.5, y: h)
            ))
            ctx.stroke(crest1, with: .color(spiceGlow.opacity(0.28)), lineWidth: 1)

            // Mid sweeping sunlit dune.
            var crest2 = Path()
            crest2.move(to: CGPoint(x: 0, y: h * 0.82))
            crest2.addCurve(to: CGPoint(x: w, y: h * 0.66),
                            control1: CGPoint(x: w * 0.40, y: h * 0.88),
                            control2: CGPoint(x: w * 0.66, y: h * 0.46))
            var dune2 = crest2
            dune2.addLine(to: CGPoint(x: w, y: h))
            dune2.addLine(to: CGPoint(x: 0, y: h))
            dune2.closeSubpath()
            ctx.fill(dune2, with: .linearGradient(
                Gradient(colors: [spice.opacity(0.50), Color(red: 0.24, green: 0.14, blue: 0.07)]),
                startPoint: CGPoint(x: w * 0.82, y: h * 0.62), endPoint: CGPoint(x: w * 0.4, y: h)
            ))
            ctx.stroke(crest2, with: .color(spiceGlow.opacity(0.52)), lineWidth: 1.2)

            // Foreground basalt shadow ridge.
            var crest3 = Path()
            crest3.move(to: CGPoint(x: 0, y: h * 0.94))
            crest3.addCurve(to: CGPoint(x: w, y: h * 0.84),
                            control1: CGPoint(x: w * 0.42, y: h * 0.80),
                            control2: CGPoint(x: w * 0.72, y: h * 0.96))
            var dune3 = crest3
            dune3.addLine(to: CGPoint(x: w, y: h))
            dune3.addLine(to: CGPoint(x: 0, y: h))
            dune3.closeSubpath()
            ctx.fill(dune3, with: .color(obsidian.opacity(0.92)))
            ctx.stroke(crest3, with: .color(spice.opacity(0.20)), lineWidth: 1)
        }
        .overlay(
            LinearGradient(
                colors: [obsidian.opacity(0.94), obsidian.opacity(0.76), .clear],
                startPoint: .leading,
                endPoint: .trailing
            )
        )
    }
}
