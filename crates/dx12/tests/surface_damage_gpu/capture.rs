//! Desktop capture witness for surface-damage presentation tests.
//!
//! The fixture deliberately reads the composed desktop instead of the window
//! DC: a flip-model DXGI surface is presented by the compositor, not painted
//! into the application's GDI client DC. The owning test makes its thread
//! DPI-aware, so the client-to-screen coordinates below are physical pixels.

use std::{
    ffi::c_void,
    fs,
    mem::size_of,
    path::Path,
    thread,
    time::{Duration, Instant},
};
use windows::Win32::{
    Foundation::{HWND, POINT, RECT},
    Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, ClientToScreen, CreateCompatibleDC,
        CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GdiFlush, GetDC, ReleaseDC,
        SRCCOPY, SelectObject,
    },
    UI::WindowsAndMessaging::{
        DispatchMessageW, GetClientRect, MSG, PM_REMOVE, PeekMessageW, TranslateMessage,
    },
};

const POLL_INTERVAL: Duration = Duration::from_millis(16);
const POLL_TIMEOUT: Duration = Duration::from_secs(2);

struct Capture {
    width: usize,
    height: usize,
    /// Top-down 32-bit BGRX pixels.
    pixels: Vec<u8>,
}

/// Waits for the composed client image and verifies four evenly-spaced pixels
/// on its middle row. `expected` is RGB, ordered left to right.
pub(super) fn assert_frame(hwnd: HWND, label: &str, expected: [[u8; 3]; 4], directory: &Path) {
    let deadline = Instant::now() + POLL_TIMEOUT;
    loop {
        pump_messages();
        let capture = capture_client(hwnd);
        let actual = sample_middle(&capture);
        if actual == expected {
            println!(
                "surface frame {label}: {}x{}, RGB {actual:?}",
                capture.width, capture.height
            );
            save_evidence(&capture, label, directory);
            return;
        }
        if Instant::now() >= deadline {
            panic!(
                "{label}: desktop frame did not converge within {POLL_TIMEOUT:?}; expected {expected:?}, last observed {actual:?}"
            );
        }
        thread::sleep(POLL_INTERVAL);
    }
}

fn pump_messages() {
    let mut message = MSG::default();
    // SAFETY: the thread owns its Windows message queue; every removed message
    // is forwarded using the standard Translate/Dispatch pair before capture.
    while unsafe { PeekMessageW(&mut message, None, 0, 0, PM_REMOVE) }.as_bool() {
        // SAFETY: `message` was initialized by PeekMessageW.
        unsafe {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

fn capture_client(hwnd: HWND) -> Capture {
    let mut client = RECT::default();
    // SAFETY: hwnd belongs to the live test window for this call.
    unsafe { GetClientRect(hwnd, &mut client) }.expect("GetClientRect failed");
    let width = client.right - client.left;
    let height = client.bottom - client.top;
    assert!(
        width > 0 && height > 0,
        "surface client area is empty: {client:?}"
    );
    let mut origin = POINT { x: 0, y: 0 };
    // SAFETY: hwnd and the POINT storage are valid. The owning fixture makes
    // this thread DPI-aware, therefore these are physical desktop coordinates.
    assert!(
        unsafe { ClientToScreen(hwnd, &mut origin) }.as_bool(),
        "ClientToScreen failed"
    );

    // SAFETY: a null HWND obtains the screen DC; it is released before return.
    let screen = unsafe { GetDC(None) };
    assert!(!screen.is_invalid(), "GetDC(screen) failed");
    // SAFETY: memory DC is paired with DeleteDC below.
    let memory = unsafe { CreateCompatibleDC(Some(screen)) };
    assert!(!memory.is_invalid(), "CreateCompatibleDC failed");
    let mut bits: *mut c_void = std::ptr::null_mut();
    let info = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: width,
            // A negative height asks GDI for top-down rows.
            biHeight: -height,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    // SAFETY: the initialized BITMAPINFO describes a 32-bit top-down DIB;
    // `bits` receives its lifetime-bound writable storage.
    let bitmap = unsafe {
        CreateDIBSection(Some(screen), &info, DIB_RGB_COLORS, &mut bits, None, 0)
            .expect("CreateDIBSection failed")
    };
    // SAFETY: the bitmap is live and selected only into this private memory DC.
    let old = unsafe { SelectObject(memory, bitmap.into()) };
    // SAFETY: both DCs and the selected DIB are valid; source coordinates are
    // physical desktop pixels computed above and the destination fits the DIB.
    unsafe {
        BitBlt(
            memory,
            0,
            0,
            width,
            height,
            Some(screen),
            origin.x,
            origin.y,
            SRCCOPY,
        )
    }
    .expect("desktop BitBlt failed");
    // SAFETY: flushes the successful BitBlt before reading the DIB's shared
    // backing bytes; no other GDI operation uses this private memory DC.
    assert!(
        unsafe { GdiFlush() }.as_bool(),
        "GdiFlush after desktop BitBlt failed"
    );
    let len = usize::try_from(width)
        .unwrap()
        .checked_mul(usize::try_from(height).unwrap())
        .and_then(|pixels| pixels.checked_mul(4))
        .expect("capture dimensions overflow");
    // SAFETY: CreateDIBSection supplied at least `len` bytes for this exact
    // 32-bit bitmap and BitBlt completed before the copy.
    let pixels = unsafe { std::slice::from_raw_parts(bits.cast::<u8>(), len).to_vec() };
    // SAFETY: restore the original selected object before deleting the DIB/DC.
    unsafe {
        SelectObject(memory, old);
        let _ = DeleteObject(bitmap.into());
        let _ = DeleteDC(memory);
        ReleaseDC(None, screen);
    }
    Capture {
        width: usize::try_from(width).unwrap(),
        height: usize::try_from(height).unwrap(),
        pixels,
    }
}

fn sample_middle(capture: &Capture) -> [[u8; 3]; 4] {
    let y = capture.height / 2;
    std::array::from_fn(|index| {
        let x = ((index * 2 + 1) * capture.width / 8).min(capture.width - 1);
        let offset = (y * capture.width + x) * 4;
        let pixel = &capture.pixels[offset..offset + 4];
        [pixel[2], pixel[1], pixel[0]]
    })
}

fn save_evidence(capture: &Capture, label: &str, directory: &Path) {
    fs::create_dir_all(directory).expect("create surface-damage evidence directory");
    let name: String = label
        .chars()
        .map(|character| match character {
            'A'..='Z' | 'a'..='z' | '0'..='9' | '_' | '-' => character,
            _ => '_',
        })
        .collect();
    let path = directory.join(format!("{name}.bmp"));
    let mut bytes = Vec::with_capacity(54 + capture.pixels.len());
    let size = 54usize
        .checked_add(capture.pixels.len())
        .expect("BMP size overflow");
    bytes.extend_from_slice(b"BM");
    bytes.extend_from_slice(&(u32::try_from(size).expect("BMP exceeds u32")).to_le_bytes());
    bytes.extend_from_slice(&[0; 4]);
    bytes.extend_from_slice(&54u32.to_le_bytes());
    bytes.extend_from_slice(&40u32.to_le_bytes());
    bytes.extend_from_slice(&(capture.width as i32).to_le_bytes());
    bytes.extend_from_slice(&(-(capture.height as i32)).to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&32u16.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&(capture.pixels.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&[0; 16]);
    bytes.extend_from_slice(&capture.pixels);
    fs::write(path, bytes).expect("write surface-damage BMP evidence");
}
