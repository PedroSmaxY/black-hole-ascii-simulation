use black_hole_ascii::app::App;
use black_hole_ascii::render::buffer::RenderMode;
use black_hole_ascii::render::hud::Lang;
use black_hole_ascii::render::raycaster::RenderBackend;

fn parse_samples(args: &[String]) -> u32 {
    for w in args.windows(2) {
        if w[0] == "--samples" {
            if let Ok(n) = w[1].parse::<u32>() {
                return n;
            }
        }
    }
    1
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = if args.iter().any(|a| a == "--ascii") {
        RenderMode::Ascii
    } else {
        RenderMode::HalfBlock
    };
    let lang = Lang::detect(&args);
    let backend = RenderBackend::from_args(&args);
    let samples = parse_samples(&args);

    let mut app = App::with_config(mode, lang, backend, samples);
    app.run();
}
