#![cfg_attr(windows, windows_subsystem = "windows")]
mod engine;
use eframe::egui;
use engine::{Device, Msg, Params, Req, Resp, Tools, View};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

fn main() -> eframe::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() == 5 && a[1] == "--headless" { headless(&a[2], &a[3], &a[4]); return Ok(()); }
    let opts = eframe::NativeOptions { viewport: egui::ViewportBuilder::default().with_inner_size([1300.0, 920.0]), ..Default::default() };
    eframe::run_native("Face Blur", opts, Box::new(|cc| { korean_font(&cc.egui_ctx); Ok(Box::new(App::new())) }))
}

/// 화면 없는 서버 시험용: face_blur --headless 입력 출력 auto|gpu|cpu (기본값 Params)
fn headless(input: &str, output: &str, dev: &str) {
    let dev = match dev { "gpu" => Device::Gpu, "cpu" => Device::Cpu, _ => Device::Auto };
    let r = (|| -> anyhow::Result<u64> {
        let tools = engine::find_tools(None).ok_or_else(|| anyhow::anyhow!("ffmpeg/ffprobe 없음"))?;
        let exe_models = std::env::current_exe()?.parent().map(|d| d.join("models")).unwrap_or_default();
        let models = if exe_models.exists() { exe_models } else { PathBuf::from("models") };
        let mut m = engine::load_models(&models, dev)?;
        eprintln!("장치: {}", m.provider);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || for msg in rx {
            match msg {
                Msg::Log(l) => eprintln!("{l}"),
                Msg::Progress { done, total, fps, faces } => eprintln!("{done}/{total} 프레임, {fps:.1} fps, 얼굴 {faces}"),
                _ => {}
            }
        });
        engine::run(&tools, &mut m, Path::new(input), Path::new(output), &Params::default(), dev != Device::Cpu, &AtomicBool::new(false), &tx)
    })();
    match r {
        Ok(n) => eprintln!("완료: {n} 프레임"),
        Err(e) => { eprintln!("오류: {e:#}"); std::process::exit(1); }
    }
}

/// egui 기본 글꼴에는 한글이 없어 네모로 보임 → 시스템 한글 글꼴을 먼저 씀
fn korean_font(ctx: &egui::Context) {
    for p in ["C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"] {
        if let Ok(b) = std::fs::read(p) {
            let mut f = egui::FontDefinitions::default();
            f.font_data.insert("kr".into(), egui::FontData::from_owned(b));
            f.families.get_mut(&egui::FontFamily::Proportional).unwrap().insert(0, "kr".into());
            f.families.get_mut(&egui::FontFamily::Monospace).unwrap().push("kr".into());
            ctx.set_fonts(f);
            return;
        }
    }
}

fn default_out(i: &Path) -> PathBuf {
    i.with_file_name(format!("{}_faceblur.mp4", i.file_stem().unwrap_or_default().to_string_lossy()))
}

struct Preview { tx: mpsc::Sender<Req>, rx: mpsc::Receiver<Resp> }

struct App {
    input: Option<PathBuf>, output: Option<PathBuf>, models: PathBuf, tools: Option<Tools>, device: Device,
    p: Params, sent_p: Params,
    pv: Option<Preview>, dur: f64, fps: f64, t: f64, view: View, zoom: bool,
    faces: Vec<(f32, f32, bool)>, ms: u128, shown_t: f64, pv_info: String, tex: Option<egui::TextureHandle>,
    job: Option<mpsc::Receiver<Msg>>, cancel: Arc<AtomicBool>, progress: Option<(u64, u64, f32, usize)>, log: Vec<String>,
}

impl App {
    fn new() -> Self {
        let exe = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
        let models = [exe.join("models"), PathBuf::from("models")].into_iter().find(|d| d.exists()).unwrap_or(exe.join("models"));
        Self { input: None, output: None, models, tools: engine::find_tools(None), device: Device::Auto,
               p: Params::default(), sent_p: Params::default(),
               pv: None, dur: 0.0, fps: 30.0, t: 0.0, view: View::Range, zoom: false,
               faces: vec![], ms: 0, shown_t: 0.0, pv_info: String::new(), tex: None,
               job: None, cancel: Arc::new(AtomicBool::new(false)), progress: None, log: vec![] }
    }

    fn models_ok(&self) -> bool {
        self.models.join("face_detection_yunet_2023mar.onnx").exists() && self.models.join("bisenet_face_parsing.onnx").exists()
    }

    fn send(&self, r: Req) { if let Some(pv) = &self.pv { let _ = pv.tx.send(r); } }

    /// 입력·모델·장치가 바뀌면 미리보기 스레드를 새로 띄움 (옛 스레드는 채널이 끊겨 스스로 끝남)
    fn restart_preview(&mut self, ctx: &egui::Context) {
        self.pv = None; self.tex = None; self.faces.clear();
        let (Some(tools), Some(input)) = (self.tools.clone(), self.input.clone()) else { return };
        if !self.models_ok() { self.pv_info = "모델 파일이 없어 미리보기를 못 함".into(); return; }
        let (tq, rq) = mpsc::channel();
        let (ts, rs) = mpsc::channel();
        let (dir, dev, c) = (self.models.clone(), self.device, ctx.clone());
        std::thread::spawn(move || engine::preview_worker(tools, dir, dev, input, rq, ts, move || c.request_repaint()));
        let _ = tq.send(Req { t: Some(self.t), p: Some(self.p.clone()), view: Some(self.view), zoom: Some(self.zoom) });
        self.sent_p = self.p.clone();
        self.pv = Some(Preview { tx: tq, rx: rs });
        self.pv_info = "모델 불러오는 중…".into();
    }

    fn start_job(&mut self) {
        let (Some(tools), Some(input)) = (self.tools.clone(), self.input.clone()) else { return };
        let output = self.output.clone().unwrap_or_else(|| default_out(&input));
        if output == input { self.log.push("오류: 저장 파일이 입력 파일과 같음".into()); return; }
        let (models, dev, p, cancel) = (self.models.clone(), self.device, self.p.clone(), self.cancel.clone());
        cancel.store(false, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        self.job = Some(rx); self.progress = None;
        std::thread::spawn(move || {
            let r = (|| -> anyhow::Result<String> {
                let mut m = engine::load_models(&models, dev)?;
                let _ = tx.send(Msg::Log(format!("전체 처리 장치: {}", m.provider)));
                let n = engine::run(&tools, &mut m, &input, &output, &p, dev != Device::Cpu, &cancel, &tx)?;
                Ok(format!("완료: {} ({n} 프레임)", output.display()))
            })();
            let _ = tx.send(Msg::Done(r.map_err(|e| format!("{e:#}"))));
        });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        if let Some(pv) = &self.pv {
            for r in pv.rx.try_iter() {
                match r {
                    Resp::Info { duration, fps, provider } => { self.dur = duration; self.fps = fps; self.pv_info = format!("미리보기 장치: {provider}"); }
                    Resp::Frame { img, t, faces, ms } => {
                        let ci = egui::ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw());
                        self.tex = Some(ctx.load_texture("pv", ci, Default::default()));
                        self.faces = faces; self.ms = ms; self.shown_t = t;
                    }
                    Resp::Err(e) => self.pv_info = format!("미리보기 오류: {e}"),
                }
            }
        }
        if let Some(job) = &self.job {
            let mut done = false;
            for msg in job.try_iter() {
                match msg {
                    Msg::Log(l) => self.log.push(l),
                    Msg::Progress { done: d, total, fps, faces } => self.progress = Some((d, total, fps, faces)),
                    Msg::Preview(_) => {}
                    Msg::Done(r) => { self.log.push(r.unwrap_or_else(|e| format!("오류: {e}"))); done = true; }
                }
            }
            if done { self.job = None; } else { ctx.request_repaint_after(Duration::from_millis(100)); }
        }
        if self.pv.is_some() && !ctx.wants_keyboard_input() {
            let (l, r) = ctx.input(|i| (i.key_pressed(egui::Key::ArrowLeft), i.key_pressed(egui::Key::ArrowRight)));
            if l || r {
                let step = 1.0 / self.fps.max(1.0);
                self.t = (self.t + if r { step } else { -step }).clamp(0.0, self.dur);
                self.send(Req { t: Some(self.t), ..Default::default() });
            }
        }
        let (green, red) = (egui::Color32::from_rgb(80, 200, 120), egui::Color32::from_rgb(230, 80, 80));
        let busy = self.job.is_some();

        egui::TopBottomPanel::top("files").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(!busy, egui::Button::new("입력 영상…")).clicked() {
                    if let Some(f) = rfd::FileDialog::new().add_filter("영상", &["mp4", "mov", "mkv", "avi"]).pick_file() {
                        self.output = Some(default_out(&f)); self.input = Some(f); self.t = 0.0;
                        self.restart_preview(ctx);
                    }
                }
                ui.label(self.input.as_ref().map(|p| p.display().to_string()).unwrap_or("(선택 안 함)".into()));
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(!busy, egui::Button::new("저장 위치…")).clicked() {
                    if let Some(f) = rfd::FileDialog::new().add_filter("mp4", &["mp4"]).save_file() { self.output = Some(f); }
                }
                ui.label(self.output.as_ref().map(|p| p.display().to_string()).unwrap_or_default());
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(!busy, egui::Button::new("모델 폴더…")).clicked() {
                    if let Some(d) = rfd::FileDialog::new().pick_folder() { self.models = d; self.restart_preview(ctx); }
                }
                ui.label(self.models.display().to_string());
                if self.models_ok() { ui.colored_label(green, "모델 있음"); } else { ui.colored_label(red, "모델 없음"); }
            });
            ui.horizontal(|ui| {
                if let Some(t) = &self.tools { ui.colored_label(green, format!("ffmpeg: {}", t.ffmpeg.display())); } else {
                    ui.colored_label(red, "ffmpeg/ffprobe 를 찾지 못함");
                    if ui.button("ffmpeg 폴더…").clicked() {
                        if let Some(d) = rfd::FileDialog::new().pick_folder() { self.tools = engine::find_tools(Some(&d)); self.restart_preview(ctx); }
                    }
                }
            });
            ui.add_space(4.0);
        });

        egui::SidePanel::left("params").default_width(330.0).show(ctx, |ui| {
            ui.heading("장치");
            let old = self.device;
            egui::ComboBox::from_id_salt("dev").selected_text(format!("{:?}", self.device)).show_ui(ui, |ui| {
                for d in [Device::Auto, Device::Gpu, Device::Cpu] { ui.selectable_value(&mut self.device, d, format!("{d:?}")); }
            });
            if self.device != old { self.restart_preview(ctx); }
            ui.label(&self.pv_info);

            ui.separator();
            ui.heading("미리보기");
            let (ov, oz) = (self.view, self.zoom);
            ui.radio_value(&mut self.view, View::Range, "범위 (빨강 = 가림, 노랑 = 경계, 초록 상자 = 검출)");
            ui.radio_value(&mut self.view, View::Result, "결과");
            ui.radio_value(&mut self.view, View::SideBySide, "원본 | 결과");
            ui.checkbox(&mut self.zoom, "얼굴 확대");
            if self.view != ov || self.zoom != oz { self.send(Req { view: Some(self.view), zoom: Some(self.zoom), ..Default::default() }); }

            ui.separator();
            ui.heading("가리는 범위 (얼굴 너비 비율)");
            ui.add(egui::Slider::new(&mut self.p.offset, 0.0..=0.3).text("윤곽 밖 넓힘 (오프셋)"));
            ui.add(egui::Slider::new(&mut self.p.feather, 0.0..=0.2).text("경계 부드럽게 (페더)"));
            ui.heading("가리는 세기");
            ui.add(egui::Slider::new(&mut self.p.blur, 0.02..=0.4).text("블러"));
            ui.add(egui::Slider::new(&mut self.p.noise, 0.0..=60.0).text("노이즈"));
            ui.heading("검출");
            ui.add(egui::Slider::new(&mut self.p.score, engine::MIN_SCORE..=0.95).text("검출 문턱 (낮추면 더 많이 잡음)"));
            ui.add(egui::Slider::new(&mut self.p.hold, 0..=60).text("놓쳐도 유지 (프레임, 전체 처리에만)"));
            ui.checkbox(&mut self.p.preview, "결과 영상도 빨강으로 (확인용)");
            if self.p != self.sent_p { self.send(Req { p: Some(self.p.clone()), ..Default::default() }); self.sent_p = self.p.clone(); }

            ui.separator();
            let ready = self.tools.is_some() && self.input.is_some() && self.models_ok();
            ui.add_enabled_ui(ready && !busy, |ui| { if ui.button("전체 처리 시작").clicked() { self.start_job(); } });
            if busy && ui.button("취소").clicked() { self.cancel.store(true, Ordering::Relaxed); }
            if let Some((d, t, fps, f)) = self.progress {
                let frac = if t > 0 { d as f32 / t as f32 } else { 0.0 };
                let eta = if fps > 0.0 { t.saturating_sub(d) as f32 / fps } else { 0.0 };
                ui.add(egui::ProgressBar::new(frac.min(1.0)).text(format!("{d}/{t}, {fps:.1} fps, 얼굴 {f}, 약 {eta:.0} 초 남음")));
            }
        });

        egui::TopBottomPanel::bottom("log").resizable(true).default_height(110.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| { for l in &self.log { ui.monospace(l); } });
        });

        egui::TopBottomPanel::bottom("time").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let step = 1.0 / self.fps.max(1.0);
                let mut moved = false;
                if ui.button("◀ 1초").clicked() { self.t = (self.t - 1.0).max(0.0); moved = true; }
                if ui.button("◀").clicked() { self.t = (self.t - step).max(0.0); moved = true; }
                ui.spacing_mut().slider_width = (ui.available_width() - 330.0).max(100.0);
                moved |= ui.add(egui::Slider::new(&mut self.t, 0.0..=self.dur.max(0.01)).step_by(step).show_value(false)).changed();
                if ui.button("▶").clicked() { self.t = (self.t + step).min(self.dur); moved = true; }
                if ui.button("1초 ▶").clicked() { self.t = (self.t + 1.0).min(self.dur); moved = true; }
                ui.label(format!("{:.2} / {:.2} s (프레임 {})", self.t, self.dur, (self.t * self.fps).round()));
                if moved { self.send(Req { t: Some(self.t), ..Default::default() }); }
            });
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            let list: Vec<String> = self.faces.iter()
                .map(|(s, w, on)| format!("{} {s:.2} (폭 {w:.0} px)", if *on { "●" } else { "○" })).collect();
            ui.label(format!("{:.2} s | 얼굴 후보 {}: {} | 미리보기 {} ms", self.shown_t, self.faces.len(), list.join(", "), self.ms));
            if let Some(tex) = &self.tex {
                let s = tex.size_vec2();
                let k = (ui.available_width() / s.x).min(ui.available_height() / s.y);
                ui.image((tex.id(), s * k));
            } else {
                ui.label("입력 영상, 모델, ffmpeg 를 지정하면 여기에 미리보기가 나옵니다.");
            }
        });
    }
}
