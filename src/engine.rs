//! 얼굴만 분할해 윤곽 밖으로 조금 넓히고, 그 안을 가우시안 블러 + 노이즈로 가린다.
//! 미리보기(preview_worker)와 전체 처리(run: 2 패스, 궤적 추적)는 같은 함수 detect_all → face_seg → alpha → blend 를 쓴다.
use anyhow::{bail, Context, Result};
use image::{imageops, GrayImage, Luma, Rgb, RgbImage};
use imageproc::{distance_transform::euclidean_squared_distance_transform, drawing::draw_hollow_rect_mut,
                filter::gaussian_blur_f32, rect::Rect};
use ort::{session::Session, value::Tensor};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

const DET: u32 = 640;
const SEG: u32 = 512;
// BiSeNet 19 부위 중 얼굴만: 1 피부 … 13 아랫입술 (14 목, 15 목걸이, 16 옷, 17 머리카락, 18 모자 제외)
const FACE: [bool; 19] = [false, true, true, true, true, true, true, true, true, true, true, true, true, true,
                          false, false, false, false, false];
const TEX: usize = 128;
pub const MIN_SCORE: f32 = 0.3;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Device { Auto, Gpu, Cpu }

#[derive(Clone, PartialEq)]
pub struct Params { pub offset: f32, pub feather: f32, pub blur: f32, pub noise: f32, pub hold: u32, pub score: f32, pub preview: bool }
impl Default for Params {
    fn default() -> Self { Self { offset: 0.05, feather: 0.04, blur: 0.12, noise: 18.0, hold: 12, score: 0.6, preview: false } }
}

pub enum Msg { Log(String), Progress { done: u64, total: u64, fps: f32, faces: usize }, Preview(RgbImage), Done(Result<String, String>) }

// ---------------------------------------------------------------- ffmpeg
#[derive(Clone)]
pub struct Tools { pub ffmpeg: PathBuf, pub ffprobe: PathBuf }

fn cmd(p: &Path) -> Command {
    let mut c = Command::new(p);
    #[cfg(windows)]
    { use std::os::windows::process::CommandExt; c.creation_flags(0x0800_0000); } // CREATE_NO_WINDOW
    c
}

/// 사용자가 고른 폴더 → exe 옆 ffmpeg\bin → exe 옆 → PATH
pub fn find_tools(extra: Option<&Path>) -> Option<Tools> {
    let exe = |n: &str| if cfg!(windows) { format!("{n}.exe") } else { n.to_string() };
    let mut dirs: Vec<PathBuf> = extra.map(|p| vec![p.to_path_buf()]).unwrap_or_default();
    if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        dirs.push(d.join("ffmpeg").join("bin")); dirs.push(d);
    }
    for d in dirs {
        let (f, p) = (d.join(exe("ffmpeg")), d.join(exe("ffprobe")));
        if f.exists() && p.exists() { return Some(Tools { ffmpeg: f, ffprobe: p }); }
    }
    let ok = |n: &str| cmd(Path::new(n)).arg("-version").stdout(Stdio::null()).stderr(Stdio::null())
        .status().map(|s| s.success()).unwrap_or(false);
    (ok("ffmpeg") && ok("ffprobe")).then(|| Tools { ffmpeg: "ffmpeg".into(), ffprobe: "ffprobe".into() })
}

pub struct VideoInfo { pub w: u32, pub h: u32, pub fps: String, pub fps_f: f64, pub frames: u64 }

pub fn probe(t: &Tools, input: &Path) -> Result<VideoInfo> {
    let o = cmd(&t.ffprobe).args(["-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate:stream_side_data_list=rotation:format=duration", "-of", "default=nw=1"])
        .arg(input).output().context("ffprobe 실행 실패")?;
    if !o.status.success() { bail!("ffprobe 실패: {}", String::from_utf8_lossy(&o.stderr)); }
    let s = String::from_utf8_lossy(&o.stdout).to_string();
    let get = |k: &str| s.lines().find_map(|l| l.trim().strip_prefix(k)).map(str::to_string);
    let (mut w, mut h): (u32, u32) = (get("width=").context("width")?.parse()?, get("height=").context("height")?.parse()?);
    if let Some(r) = get("rotation=") { if matches!(r.trim().trim_start_matches('-'), "90" | "270") { std::mem::swap(&mut w, &mut h); } }
    let fps = get("avg_frame_rate=").filter(|f| f != "0/0").context("프레임률")?;
    let mut it = fps.split('/');
    let fps_f = it.next().unwrap_or("0").parse::<f64>()? / it.next().unwrap_or("1").parse::<f64>()?.max(1.0);
    let dur: f64 = get("duration=").and_then(|d| d.parse().ok()).unwrap_or(0.0);
    Ok(VideoInfo { w, h, fps, fps_f, frames: (dur * fps_f).round() as u64 })
}

fn encoder_works(t: &Tools, e: &str) -> bool {
    cmd(&t.ffmpeg).args(["-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2", "-c:v", e, "-f", "null", "-"])
        .stdout(Stdio::null()).stderr(Stdio::null()).status().map(|s| s.success()).unwrap_or(false)
}

pub fn pick_encoder(t: &Tools, try_hw: bool) -> &'static str {
    if try_hw { for e in ["h264_nvenc", "h264_amf", "h264_qsv"] { if encoder_works(t, e) { return e; } } }
    "libx264"
}

// ---------------------------------------------------------------- 모델
pub struct Models { det: Session, seg: Session, pub provider: String }

#[cfg(windows)] const GPU_NAME: &str = "GPU (DirectML)";
#[cfg(not(windows))] const GPU_NAME: &str = "GPU (CUDA)";

fn gpu_session(p: &Path) -> Result<Session> {
    #[cfg(windows)]
    {
        use ort::execution_providers::DirectMLExecutionProvider;
        // DirectML 은 메모리 패턴 최적화와 병렬 실행을 지원하지 않음 (ONNX Runtime 문서)
        Ok(Session::builder()?.with_memory_pattern(false)?.with_parallel_execution(false)?
            .with_execution_providers([DirectMLExecutionProvider::default().build().error_on_failure()])?.commit_from_file(p)?)
    }
    #[cfg(not(windows))]
    {
        use ort::execution_providers::CUDAExecutionProvider;
        Ok(Session::builder()?.with_execution_providers([CUDAExecutionProvider::default().build().error_on_failure()])?.commit_from_file(p)?)
    }
}

fn cpu_session(p: &Path) -> Result<Session> {
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    Ok(Session::builder()?.with_intra_threads(n)?.commit_from_file(p)?)
}

pub fn load_models(dir: &Path, dev: Device) -> Result<Models> {
    let (dp, sp) = (dir.join("face_detection_yunet_2023mar.onnx"), dir.join("bisenet_face_parsing.onnx"));
    for p in [&dp, &sp] { if !p.exists() { bail!("모델 파일 없음: {}", p.display()); } }
    let gpu = || -> Result<(Session, Session)> { Ok((gpu_session(&dp)?, gpu_session(&sp)?)) };
    let cpu = |why: String| -> Result<Models> { Ok(Models { det: cpu_session(&dp)?, seg: cpu_session(&sp)?, provider: why }) };
    match dev {
        Device::Cpu => cpu("CPU".into()),
        Device::Gpu => { let (det, seg) = gpu().context("GPU 초기화 실패")?; Ok(Models { det, seg, provider: GPU_NAME.into() }) }
        Device::Auto => match gpu() {
            Ok((det, seg)) => Ok(Models { det, seg, provider: GPU_NAME.into() }),
            Err(e) => cpu(format!("CPU (GPU 실패: {e:#})")),
        },
    }
}

// ---------------------------------------------------------------- 검출
#[derive(Clone, Copy)]
pub struct B { pub x: f32, pub y: f32, pub w: f32, pub h: f32 }

fn iou(a: B, b: B) -> f32 {
    let i = ((a.x + a.w).min(b.x + b.w) - a.x.max(b.x)).max(0.0) * ((a.y + a.h).min(b.y + b.h) - a.y.max(b.y)).max(0.0);
    i / (a.w * a.h + b.w * b.h - i + 1e-6)
}

/// YuNet 2023mar: 입력 1x3x640x640 BGR 0~255(왼쪽 위 정렬, 나머지 0), 출력 cls/obj/bbox_{8,16,32}.
/// 문턱 MIN_SCORE 로 한 번만 검출 + NMS. 나중에 문턱으로 거른 결과가 그 문턱으로 다시 검출한 결과와 같다.
fn detect_all(det: &mut Session, img: &RgbImage) -> Result<Vec<(f32, B)>> {
    let s = DET as f32 / img.width().max(img.height()) as f32;
    let small = imageops::resize(img, ((img.width() as f32 * s) as u32).max(1), ((img.height() as f32 * s) as u32).max(1),
                                 imageops::FilterType::Triangle);
    let n = (DET * DET) as usize;
    let mut x = vec![0f32; 3 * n];
    for (px, py, p) in small.enumerate_pixels() {
        let i = (py * DET + px) as usize;
        x[i] = p[2] as f32; x[n + i] = p[1] as f32; x[2 * n + i] = p[0] as f32;
    }
    let out = det.run(ort::inputs![Tensor::from_array(([1usize, 3, DET as usize, DET as usize], x.into_boxed_slice()))?])?;
    let mut cand: Vec<(f32, B)> = vec![];
    for st in [8u32, 16, 32] {
        let g = DET / st;
        let (_, cls) = out[format!("cls_{st}").as_str()].try_extract_tensor::<f32>()?;
        let (_, obj) = out[format!("obj_{st}").as_str()].try_extract_tensor::<f32>()?;
        let (_, bb) = out[format!("bbox_{st}").as_str()].try_extract_tensor::<f32>()?;
        for i in 0..(g * g) as usize {
            let sc = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
            if sc < MIN_SCORE { continue; }
            let (c, r, f) = ((i as u32 % g) as f32, (i as u32 / g) as f32, st as f32);
            let (cx, cy, w, h) = ((c + bb[4 * i]) * f, (r + bb[4 * i + 1]) * f, bb[4 * i + 2].exp() * f, bb[4 * i + 3].exp() * f);
            cand.push((sc, B { x: (cx - w / 2.0) / s, y: (cy - h / 2.0) / s, w: w / s, h: h / s }));
        }
    }
    cand.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut keep: Vec<(f32, B)> = vec![];
    for (sc, b) in cand { if keep.iter().all(|(_, k)| iou(*k, b) < 0.3) { keep.push((sc, b)); } }
    Ok(keep)
}

// ---------------------------------------------------------------- 분할·영역·효과
/// 얼굴 하나의 분할 결과(무거운 부분). 오프셋·페더·블러·노이즈가 바뀌어도 다시 계산하지 않는다.
pub struct FaceSeg { pub b: B, pub score: f32, x0: i64, y0: i64, prob: GrayImage /* side×side, 얼굴일 확률 0~255 */ }

fn crop_sq(img: &RgbImage, x0: i64, y0: i64, side: u32) -> RgbImage {
    let (w, h) = (img.width() as i64, img.height() as i64);
    RgbImage::from_fn(side, side, |x, y| *img.get_pixel((x0 + x as i64).clamp(0, w - 1) as u32, (y0 + y as i64).clamp(0, h - 1) as u32))
}

fn face_seg(seg: &mut Session, img: &RgbImage, b: B, score: f32) -> Result<FaceSeg> {
    let side = (b.w.max(b.h) * 1.6).round().max(16.0) as u32;
    let (x0, y0) = ((b.x + b.w / 2.0) as i64 - side as i64 / 2, (b.y + b.h / 2.0) as i64 - side as i64 / 2);
    let inp = imageops::resize(&crop_sq(img, x0, y0, side), SEG, SEG, imageops::FilterType::Triangle);
    let n = (SEG * SEG) as usize;
    let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
    let mut x = vec![0f32; 3 * n];
    for (px, py, q) in inp.enumerate_pixels() {
        let i = (py * SEG + px) as usize;
        for c in 0..3 { x[c * n + i] = (q[c] as f32 / 255.0 - mean[c]) / std[c]; }
    }
    let out = seg.run(ort::inputs![Tensor::from_array(([1usize, 3, SEG as usize, SEG as usize], x.into_boxed_slice()))?])?;
    let (_, lg) = out[0].try_extract_tensor::<f32>()?;
    let mut pm = GrayImage::new(SEG, SEG);
    for i in 0..n {
        let mx = (0..19).map(|c| lg[c * n + i]).fold(f32::MIN, f32::max);
        let (mut all, mut face) = (0f32, 0f32);
        for c in 0..19 { let e = (lg[c * n + i] - mx).exp(); all += e; if FACE[c] { face += e; } }
        pm.as_mut()[i] = (255.0 * face / all) as u8;
    }
    Ok(FaceSeg { b, score, x0, y0, prob: imageops::resize(&pm, side, side, imageops::FilterType::Triangle) })
}

/// 가림 정도 0~1: 얼굴 윤곽 + 유클리드 offset 까지 1, 그 밖 feather 띠에서 0 으로. 순수 CPU, 수 ms
fn alpha(fs: &FaceSeg, p: &Params) -> Vec<f32> {
    let side = fs.prob.width();
    let core = GrayImage::from_fn(side, side, |x, y| Luma([if fs.prob.get_pixel(x, y)[0] >= 128 { 255 } else { 0 }]));
    if core.pixels().all(|q| q[0] == 0) { return vec![0.0; (side * side) as usize]; }
    let d2 = euclidean_squared_distance_transform(&core);       // 얼굴(0 이 아닌 픽셀)까지 거리²
    let (off, fea) = ((fs.b.w * p.offset).max(0.5), (fs.b.w * p.feather).max(0.5));
    d2.pixels().map(|d| {
        let d = (d[0] as f32).sqrt();
        if d <= off { 1.0 } else if d >= off + fea { 0.0 } else { let t = 1.0 - (d - off) / fea; t * t * (3.0 - 2.0 * t) }
    }).collect()
}

fn gauss(r: &mut StdRng) -> f32 {
    let (u1, u2): (f32, f32) = (r.gen_range(1e-7..1.0), r.gen());
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn noise_tex(seed: u64) -> Vec<f32> { let mut r = StdRng::seed_from_u64(seed); (0..TEX * TEX).map(|_| gauss(&mut r)).collect() }

fn blend(img: &mut RgbImage, fs: &FaceSeg, a: &[f32], tex: &[f32], p: &Params) {
    let side = fs.prob.width() as i64;
    let (w, h, b) = (img.width() as i64, img.height() as i64, fs.b);
    let blurred = gaussian_blur_f32(&crop_sq(img, fs.x0, fs.y0, side as u32), (b.w * p.blur).max(2.0));
    for y in 0..side {
        for x in 0..side {
            let al = a[(y * side + x) as usize];
            let (fx, fy) = (fs.x0 + x, fs.y0 + y);
            if al == 0.0 || fx < 0 || fy < 0 || fx >= w || fy >= h { continue; }
            let q = blurred.get_pixel(x as u32, y as u32);
            // 노이즈는 얼굴 좌표에 붙은 고정 무늬: 얼굴이 움직여도 반짝이지 않음
            let u = (((fx as f32 - b.x) / b.w * 64.0) as i64).rem_euclid(TEX as i64) as usize;
            let v = (((fy as f32 - b.y) / b.w * 64.0) as i64).rem_euclid(TEX as i64) as usize;
            let nz = tex[v * TEX + u] * p.noise;
            let o = img.get_pixel_mut(fx as u32, fy as u32);
            for c in 0..3 { o[c] = (o[c] as f32 * (1.0 - al) + (q[c] as f32 + nz) * al).clamp(0.0, 255.0) as u8; }
        }
    }
}

/// 범위 보기: 빨강 = 가림 정도, 노랑 = 50 % 경계선
fn overlay(img: &mut RgbImage, fs: &FaceSeg, a: &[f32]) {
    let side = fs.prob.width() as i64;
    let (w, h) = (img.width() as i64, img.height() as i64);
    for y in 0..side {
        for x in 0..side {
            let v = a[(y * side + x) as usize];
            let (fx, fy) = (fs.x0 + x, fs.y0 + y);
            if v == 0.0 || fx < 0 || fy < 0 || fx >= w || fy >= h { continue; }
            let edge = v >= 0.5 && [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|(dx, dy)| {
                let (nx, ny) = (x + dx, y + dy);
                nx < 0 || ny < 0 || nx >= side || ny >= side || a[(ny * side + nx) as usize] < 0.5
            });
            let o = img.get_pixel_mut(fx as u32, fy as u32);
            if edge { *o = Rgb([255, 230, 0]); } else {
                let k = 0.55 * v;
                *o = Rgb([(o[0] as f32 * (1.0 - k) + 255.0 * k) as u8, (o[1] as f32 * (1.0 - k)) as u8, (o[2] as f32 * (1.0 - k)) as u8]);
            }
        }
    }
}

// ---------------------------------------------------------------- 시간 방향 추적 (전체 처리는 2 패스)
// 영상에서 얼굴은 앞뒤 프레임에 계속 겹친다. 1 패스: 프레임마다 낮은 문턱(MIN_SCORE)으로 검출만 한다.
// 그다음 검출을 시간 순으로 이어 궤적을 만들고, 궤적 단위로 판정한다.
//  · 정밀도: 점수가 높은 검출이 하나도 없거나 너무 짧은 궤적(한두 프레임 튀는 오검출)은 버린다.
//  · 검출률: 확정된 궤적 안에서는 낮은 점수 검출도 살리고, 놓친 프레임은 앞뒤 검출을 직선으로 이어 채우고,
//    궤적 앞뒤 hold 프레임도 가린다(앞쪽 연장은 한 프레임씩 처리하는 방식으론 불가능).
//  · 안정성: 상자를 앞뒤 ±3 프레임 이동평균으로 다듬고(지연 없음), 분할 확률도 앞뒤 ±2 프레임을 가중 평균한다.
type Dets = Vec<Vec<(f32, B)>>;   // 프레임별 검출 (점수, 상자)
const GAP: usize = 30;            // 이 프레임 수까지 검출이 끊겨도 같은 얼굴로 이음
const MIN_LEN: usize = 3;         // 문턱을 넘는 궤적이 되려면 필요한 검출 수 (점수 0.9 이상이면 1 개로 충분)
const SMOOTH: usize = 3;
const R: usize = 2;
const WT: [f32; 2 * R + 1] = [1.0, 2.0, 3.0, 2.0, 1.0];

fn lerp(a: B, b: B, t: f32) -> B { B { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, w: a.w + (b.w - a.w) * t, h: a.h + (b.h - a.h) * t } }

fn mean_box(v: &[B]) -> B {
    let n = v.len() as f32;
    B { x: v.iter().map(|b| b.x).sum::<f32>() / n, y: v.iter().map(|b| b.y).sum::<f32>() / n,
        w: v.iter().map(|b| b.w).sum::<f32>() / n, h: v.iter().map(|b| b.h).sum::<f32>() / n }
}

/// 같은 얼굴일 가능성: 상자가 겹치면 IoU, 안 겹쳐도 중심이 가까우면 작은 양수, 아니면 0
fn near(a: B, b: B) -> f32 {
    let v = iou(a, b);
    if v > 0.15 { return v; }
    let d = ((a.x + a.w / 2.0 - b.x - b.w / 2.0).powi(2) + (a.y + a.h / 2.0 - b.y - b.h / 2.0).powi(2)).sqrt();
    let lim = 0.7 * a.w.max(b.w);
    if d < lim { 0.1 * (1.0 - d / lim) + 1e-3 } else { 0.0 }
}

struct Tl { obs: Vec<(usize, f32, B)> }   // 한 얼굴의 검출들 (프레임, 점수, 상자)

fn link(dets: &Dets) -> Vec<Tl> {
    let mut all: Vec<Tl> = vec![];
    let mut active: Vec<usize> = vec![];
    for (f, ds) in dets.iter().enumerate() {
        active.retain(|&i| f - all[i].obs.last().unwrap().0 <= GAP);
        let mut used = vec![false; active.len()];
        for &(s, b) in ds {            // detect_all 이 점수 순으로 준다
            let best = active.iter().enumerate().filter(|(k, _)| !used[*k])
                .map(|(k, &i)| (near(all[i].obs.last().unwrap().2, b), k))
                .filter(|(v, _)| *v > 0.0).max_by(|a, c| a.0.total_cmp(&c.0));
            match best {
                Some((_, k)) => { used[k] = true; all[active[k]].obs.push((f, s, b)); }
                None => { all.push(Tl { obs: vec![(f, s, b)] }); active.push(all.len() - 1); used.push(true); }
            }
        }
    }
    all
}

/// 프레임별 가릴 얼굴 목록: (궤적 번호, 상자, 관측 구간 안인가). 로그에 통계를 남긴다.
fn plan(dets: &Dets, p: &Params, log: &mut dyn FnMut(String)) -> Vec<Vec<(usize, B, bool)>> {
    let n = dets.len();
    let h = p.hold as usize;
    let mut per: Vec<Vec<(usize, B, bool)>> = vec![vec![]; n];
    let (mut kept, mut cut) = (0, 0);
    for (tid, tl) in link(dets).iter().enumerate() {
        let mx = tl.obs.iter().map(|o| o.1).fold(0.0, f32::max);
        if !(mx >= 0.9 || (mx >= p.score && tl.obs.len() >= MIN_LEN)) {
            cut += 1;
            if cut <= 8 { log(format!("  버린 궤적: 프레임 {}~{}, 검출 {}개, 최고 점수 {:.2}", tl.obs[0].0, tl.obs.last().unwrap().0, tl.obs.len(), mx)); }
            continue;
        }
        kept += 1;
        let (f0, f1) = (tl.obs[0].0, tl.obs.last().unwrap().0);
        let (lo, hi) = (f0.saturating_sub(h), (f1 + h).min(n - 1));
        let (mut bx, mut k) = (Vec::with_capacity(hi - lo + 1), 0);
        for f in lo..=hi {
            while k + 1 < tl.obs.len() && tl.obs[k + 1].0 <= f { k += 1; }
            bx.push(if f <= f0 { tl.obs[0].2 } else if k + 1 >= tl.obs.len() { tl.obs[k].2 } else {
                let (a, c) = (&tl.obs[k], &tl.obs[k + 1]);
                lerp(a.2, c.2, (f - a.0) as f32 / (c.0 - a.0) as f32)
            });
        }
        for i in 0..bx.len() {
            let b = mean_box(&bx[i.saturating_sub(SMOOTH)..=(i + SMOOTH).min(bx.len() - 1)]);
            let f = lo + i;
            per[f].push((tid, b, f >= f0 && f <= f1));
        }
    }
    for v in &mut per {      // 같은 얼굴에 궤적 둘이 겹치면 큰 쪽만
        v.sort_by(|a, b| (b.1.w * b.1.h).total_cmp(&(a.1.w * a.1.h)));
        let mut keep: Vec<(usize, B, bool)> = vec![];
        for x in v.drain(..) { if keep.iter().all(|k| iou(k.1, x.1) < 0.5) { keep.push(x); } }
        *v = keep;
    }
    let direct: Vec<bool> = dets.iter().map(|d| d.iter().any(|(s, _)| *s >= p.score)).collect();
    let old = (0..n).filter(|&f| direct[f.saturating_sub(h)..=f].iter().any(|&x| x)).count();   // 예전 방식: 앞으로만 hold
    log(format!("궤적 {kept}개 확정, {cut}개 버림. 문턱 통과 검출이 있는 프레임 {}, 예전 방식(앞으로만 유지) {old}, 새 방식 {} / 전체 {n}",
                direct.iter().filter(|&&x| x).count(), per.iter().filter(|v| !v.is_empty()).count()));
    per
}

/// 앞뒤 프레임(±R)의 같은 궤적 분할 확률을 가중 평균. 한 프레임만 분할에 실패해도 이웃이 메우고, 가장자리 떨림이 줄어든다.
/// 합쳐도 얼굴이 없고 관측 구간 안이면 상자 안쪽 타원으로 대신 가린다.
fn fuse(segs: &VecDeque<Vec<(usize, FaceSeg, bool)>>, c: usize, tid: usize) -> Option<FaceSeg> {
    let me = &segs[c].iter().find(|x| x.0 == tid)?.1;
    let inside = segs[c].iter().find(|x| x.0 == tid)?.2;
    let nb: Vec<(f32, &FaceSeg)> = segs.iter().enumerate().filter_map(|(k, v)| {
        v.iter().find(|x| x.0 == tid).map(|x| (WT[(k as isize - c as isize + R as isize) as usize], &x.1))
    }).collect();
    let wsum: f32 = nb.iter().map(|x| x.0).sum();
    let side = me.prob.width();
    let mut prob = GrayImage::new(side, side);
    for y in 0..side {
        for x in 0..side {
            let (fx, fy) = (me.x0 + x as i64, me.y0 + y as i64);
            let a: f32 = nb.iter().map(|(w, s)| {
                let (nx, ny) = (fx - s.x0, fy - s.y0);
                if nx >= 0 && ny >= 0 && nx < s.prob.width() as i64 && ny < s.prob.height() as i64 { w * s.prob.get_pixel(nx as u32, ny as u32)[0] as f32 } else { 0.0 }
            }).sum();
            prob.put_pixel(x, y, Luma([(a / wsum) as u8]));
        }
    }
    if inside && prob.pixels().all(|q| q[0] < 128) {
        let (cx, cy) = (me.b.x + me.b.w / 2.0 - me.x0 as f32, me.b.y + me.b.h / 2.0 - me.y0 as f32);
        for y in 0..side { for x in 0..side {
            if ((x as f32 - cx) / (0.5 * me.b.w)).powi(2) + ((y as f32 - cy) / (0.55 * me.b.h)).powi(2) <= 1.0 { prob.put_pixel(x, y, Luma([255])); }
        } }
    }
    Some(FaceSeg { b: me.b, score: me.score, x0: me.x0, y0: me.y0, prob })
}

fn spawn_dec(t: &Tools, v: &VideoInfo, input: &Path, tx: &Sender<Msg>) -> Result<std::process::Child> {
    let mut dec = cmd(&t.ffmpeg).args(["-loglevel", "error", "-hwaccel", "auto", "-i"]).arg(input)
        .args(["-vf", &format!("fps={}", v.fps), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().context("ffmpeg(디코더) 실행 실패")?;
    drain("디코더", dec.stderr.take(), tx);
    Ok(dec)
}

// stderr 를 읽지 않으면 파이프가 차서 ffmpeg 가 멈춤 → 스레드로 비워 로그로
fn drain(name: &'static str, s: Option<impl Read + Send + 'static>, tx: &Sender<Msg>) {
    if let Some(s) = s {
        let tx = tx.clone();
        std::thread::spawn(move || for l in BufReader::new(s).lines().map_while(Result::ok) { let _ = tx.send(Msg::Log(format!("{name}: {l}"))); });
    }
}

fn read_frame(rd: &mut impl Read, buf: &mut Vec<u8>, v: &VideoInfo) -> Result<Option<RgbImage>> {
    buf.resize((v.w * v.h * 3) as usize, 0);
    match rd.read_exact(buf) {
        Ok(()) => Ok(Some(RgbImage::from_raw(v.w, v.h, std::mem::take(buf)).context("프레임 크기 불일치")?)),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn run(t: &Tools, m: &mut Models, input: &Path, output: &Path, p: &Params, try_hw_enc: bool,
           cancel: &AtomicBool, tx: &Sender<Msg>) -> Result<u64> {
    let v = probe(t, input)?;
    let enc = pick_encoder(t, try_hw_enc);
    let _ = tx.send(Msg::Log(format!("{}x{}, {} fps, 약 {} 프레임, 인코더 {enc}", v.w, v.h, v.fps, v.frames)));
    let total = v.frames * 2;
    let (t0, size) = (Instant::now(), (v.w * v.h * 3) as usize);

    // ---- 1 패스: 검출만
    let _ = tx.send(Msg::Log("1/2 단계: 전체 프레임 검출".into()));
    let mut dets: Dets = vec![];
    let mut dec = spawn_dec(t, &v, input, tx)?;
    let mut rd = dec.stdout.take().context("stdout")?;
    let mut buf = vec![0u8; size];
    let res = (|| -> Result<()> {
        while let Some(img) = read_frame(&mut rd, &mut buf, &v)? {
            if cancel.load(Ordering::Relaxed) { bail!("취소됨"); }
            dets.push(detect_all(&mut m.det, &img)?);
            buf = img.into_raw();
            let n = dets.len() as u64;
            if n % 15 == 0 { let _ = tx.send(Msg::Progress { done: n, total, fps: n as f32 / t0.elapsed().as_secs_f32(), faces: 0 }); }
        }
        Ok(())
    })();
    let _ = dec.kill();
    let _ = dec.wait();
    res?;
    if dets.is_empty() { bail!("프레임을 하나도 읽지 못함"); }
    let nf = dets.len();
    let per = plan(&dets, p, &mut |l| { let _ = tx.send(Msg::Log(l)); });
    drop(dets);

    // ---- 2 패스: 분할 + 가리기 + 인코딩 (앞뒤 R 프레임을 모아 확률을 합친다)
    let _ = tx.send(Msg::Log("2/2 단계: 분할·가리기·인코딩".into()));
    let mut dec = spawn_dec(t, &v, input, tx)?;
    let q: &[&str] = if enc == "libx264" { &["-crf", "18", "-preset", "medium"] } else { &["-b:v", "20M"] };
    let mut encp = cmd(&t.ffmpeg).args(["-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", &format!("{}x{}", v.w, v.h), "-r", &v.fps, "-i", "-", "-i"]).arg(input)
        .args(["-map", "0:v", "-map", "1:a?", "-c:v", enc]).args(q).args(["-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest"])
        .arg(output).stdin(Stdio::piped()).stderr(Stdio::piped()).spawn().context("ffmpeg(인코더) 실행 실패")?;
    drain("인코더", encp.stderr.take(), tx);
    let (mut rd, mut wr) = (dec.stdout.take().context("stdout")?, encp.stdin.take().context("stdin")?);
    let mut buf = vec![0u8; size];
    let mut imgs: VecDeque<RgbImage> = VecDeque::new();
    let mut segs: VecDeque<Vec<(usize, FaceSeg, bool)>> = VecDeque::new();
    let (mut base, mut read, mut fin) = (0usize, 0usize, 0usize);   // base: 큐 맨 앞 프레임 번호
    let mut texs: HashMap<usize, Vec<f32>> = HashMap::new();
    let res = (|| -> Result<()> {
        loop {
            if cancel.load(Ordering::Relaxed) { bail!("취소됨"); }
            let more = if read < nf { read_frame(&mut rd, &mut buf, &v)? } else { None };
            let eof = more.is_none();
            if let Some(img) = more {
                let mut ss = vec![];
                for (tid, b, inside) in per.get(read).map(|x| x.as_slice()).unwrap_or(&[]) { ss.push((*tid, face_seg(&mut m.seg, &img, *b, 1.0)?, *inside)); }
                imgs.push_back(img);
                segs.push_back(ss);
                read += 1;
            }
            // 앞뒤가 다 모인 프레임부터 내보낸다. 영상 끝에서는 남은 것을 모두.
            while fin < read && (fin + R < read || eof && read >= nf) {
                let c = fin - base;
                let ids: Vec<usize> = segs[c].iter().map(|x| x.0).collect();
                for tid in &ids {
                    let Some(fs) = fuse(&segs, c, *tid) else { continue };
                    let a = alpha(&fs, p);
                    if p.preview { overlay(&mut imgs[c], &fs, &a) } else {
                        blend(&mut imgs[c], &fs, &a, texs.entry(*tid).or_insert_with(|| noise_tex(*tid as u64 + 1)), p)
                    }
                }
                wr.write_all(imgs[c].as_raw()).context("인코더에 쓰기 실패")?;
                fin += 1;
                if fin as u64 % 15 == 0 {
                    let _ = tx.send(Msg::Progress { done: v.frames + fin as u64, total, fps: fin as f32 / (t0.elapsed().as_secs_f32()), faces: ids.len() });
                }
                if fin % 60 == 1 { let _ = tx.send(Msg::Preview(imageops::thumbnail(&imgs[c], 360, 640))); }
                while fin > base + R { let im = imgs.pop_front().unwrap(); buf = im.into_raw(); segs.pop_front(); base += 1; }
            }
            if fin >= nf { return Ok(()); }
            if eof { bail!("2 패스에서 프레임 수가 1 패스보다 적음"); }
        }
    })();
    drop(wr);
    let _ = dec.kill();
    let _ = dec.wait();
    let st = encp.wait()?;
    if let Err(e) = res { let _ = std::fs::remove_file(output); return Err(e); }
    if !st.success() { bail!("인코더 실패 ({st})"); }
    Ok(fin as u64)
}

// ---------------------------------------------------------------- 실시간 미리보기
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum View { Range, Result, SideBySide }

#[derive(Default)]
pub struct Req { pub t: Option<f64>, pub p: Option<Params>, pub view: Option<View>, pub zoom: Option<bool> }

pub enum Resp {
    Info { duration: f64, fps: f64, provider: String },
    Frame { img: RgbImage, t: f64, faces: Vec<(f32, f32, bool)>, ms: u128 },   // (점수, 얼굴 폭 px, 문턱 통과)
    Err(String),
}

fn decode_at(t: &Tools, input: &Path, sec: f64, w: u32, h: u32) -> Result<RgbImage> {
    let o = cmd(&t.ffmpeg).args(["-loglevel", "error", "-ss", &format!("{sec:.4}"), "-i"]).arg(input)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).output()?;
    RgbImage::from_raw(w, h, o.stdout).context("그 시각의 프레임을 읽지 못함")
}

fn fit(img: &RgbImage, mw: u32, mh: u32) -> RgbImage {
    let k = (mw as f32 / img.width() as f32).min(mh as f32 / img.height() as f32);
    imageops::resize(img, ((img.width() as f32 * k) as u32).max(1), ((img.height() as f32 * k) as u32).max(1), imageops::FilterType::Triangle)
}

fn zoom_rect(f: &[&FaceSeg], w: u32, h: u32) -> Option<(u32, u32, u32, u32)> {
    if f.is_empty() { return None; }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for s in f { x0 = x0.min(s.b.x); y0 = y0.min(s.b.y); x1 = x1.max(s.b.x + s.b.w); y1 = y1.max(s.b.y + s.b.h); }
    let m = (x1 - x0).max(y1 - y0) * 0.8;
    let (a, b) = ((x0 - m).max(0.0) as u32, (y0 - m).max(0.0) as u32);
    let (c, d) = (((x1 + m) as u32).min(w), ((y1 + m) as u32).min(h));
    (c > a && d > b).then(|| (a, b, c - a, d - b))
}

fn render(img: &RgbImage, segs: &[FaceSeg], p: &Params, view: View, zoom: bool) -> RgbImage {
    let active: Vec<&FaceSeg> = segs.iter().filter(|s| s.score >= p.score).collect();
    let mut res = img.clone();
    for (k, s) in active.iter().enumerate() {
        let a = alpha(s, p);
        if view == View::Range { overlay(&mut res, s, &a) } else { blend(&mut res, s, &a, &noise_tex(k as u64 + 1), p) }
    }
    if view == View::Range {
        for s in segs {
            let c = if s.score >= p.score { Rgb([0, 255, 120]) } else { Rgb([140, 140, 140]) };
            for d in 0..3i32 {
                draw_hollow_rect_mut(&mut res, Rect::at(s.b.x as i32 - d, s.b.y as i32 - d)
                    .of_size((s.b.w as i32 + 2 * d).max(1) as u32, (s.b.h as i32 + 2 * d).max(1) as u32), c);
            }
        }
    }
    let all: Vec<&FaceSeg> = segs.iter().collect();
    let (mut left, mut right) = (img.clone(), res);
    if zoom {
        if let Some((x, y, w, h)) = zoom_rect(if active.is_empty() { &all } else { &active }, img.width(), img.height()) {
            left = imageops::crop_imm(&left, x, y, w, h).to_image();
            right = imageops::crop_imm(&right, x, y, w, h).to_image();
        }
    }
    let shown = if view == View::SideBySide {
        let mut s = RgbImage::new(left.width() * 2, left.height());
        imageops::replace(&mut s, &left, 0, 0);
        imageops::replace(&mut s, &right, left.width() as i64, 0);
        s
    } else { right };
    fit(&shown, 1400, 1000)
}

/// 모델을 한 번 불러 두고 요청을 기다리는 미리보기 스레드. GUI 가 요청 채널을 버리면 끝난다.
pub fn preview_worker(tools: Tools, dir: PathBuf, dev: Device, input: PathBuf, rx: Receiver<Req>, tx: Sender<Resp>,
                      wake: impl Fn() + Send + 'static) {
    let setup = (|| -> Result<(Models, VideoInfo)> { Ok((load_models(&dir, dev)?, probe(&tools, &input)?)) })();
    let (mut m, v) = match setup {
        Ok(x) => x,
        Err(e) => { let _ = tx.send(Resp::Err(format!("{e:#}"))); wake(); return; }
    };
    let last = v.frames.max(1) as i64 - 1;
    let _ = tx.send(Resp::Info { duration: last as f64 / v.fps_f, fps: v.fps_f, provider: m.provider.clone() });
    wake();
    let (mut t, mut p, mut view, mut zoom) = (0.0f64, Params::default(), View::Range, false);
    let mut frames: VecDeque<(i64, RgbImage)> = VecDeque::new();   // 최근 24 프레임 (1080p 약 150 MB)
    let mut cur: Option<(i64, Vec<FaceSeg>)> = None;
    while let Ok(first) = rx.recv() {
        for q in std::iter::once(first).chain(rx.try_iter()) {      // 끌기 중 쌓인 요청은 마지막 값만
            if let Some(x) = q.t { t = x }
            if let Some(x) = q.p { p = x }
            if let Some(x) = q.view { view = x }
            if let Some(x) = q.zoom { zoom = x }
        }
        let t0 = Instant::now();
        let idx = ((t * v.fps_f).round() as i64).clamp(0, last);
        let step = (|| -> Result<Resp> {
            if !frames.iter().any(|(i, _)| *i == idx) {
                frames.push_back((idx, decode_at(&tools, &input, idx as f64 / v.fps_f, v.w, v.h)?));
                if frames.len() > 24 { frames.pop_front(); }
            }
            let img = &frames.iter().find(|(i, _)| *i == idx).context("프레임 보관 오류")?.1;
            if cur.as_ref().map(|c| c.0) != Some(idx) {
                let segs = detect_all(&mut m.det, img)?.into_iter().map(|(s, b)| face_seg(&mut m.seg, img, b, s)).collect::<Result<Vec<_>>>()?;
                cur = Some((idx, segs));
            }
            let segs = &cur.as_ref().context("분할 보관 오류")?.1;
            Ok(Resp::Frame { img: render(img, segs, &p, view, zoom), t: idx as f64 / v.fps_f,
                             faces: segs.iter().map(|s| (s.score, s.b.w, s.score >= p.score)).collect(), ms: t0.elapsed().as_millis() })
        })();
        let _ = tx.send(step.unwrap_or_else(|e| Resp::Err(format!("{e:#}"))));   // 한 프레임 실패해도 스레드는 계속
        wake();
    }
}
