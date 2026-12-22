// The Wake Lock API needs HTTPS or localhost. On plain HTTP we fall back to a tiny muted video,
// which must be started from a user tap.

let lock: WakeLockSentinel | null = null;
let video: HTMLVideoElement | null = null;
let painter = 0;
let wanted = false;

async function takeLock(): Promise<boolean> {
  try {
    if (!("wakeLock" in navigator)) return false;
    lock = await navigator.wakeLock.request("screen");
    return true;
  } catch {
    return false;
  }
}

async function playVideo(): Promise<boolean> {
  try {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 2;
    const context = canvas.getContext("2d");
    if (!context || !canvas.captureStream) return false;
    let tick = 0;
    const paint = () => {
      context.fillStyle = tick++ % 2 ? "#000" : "#010101";
      context.fillRect(0, 0, 2, 2);
    };
    paint();
    video = document.createElement("video");
    video.muted = true;
    video.loop = true;
    video.playsInline = true;
    video.className = "wake-video";
    video.setAttribute("aria-hidden", "true");
    video.srcObject = canvas.captureStream(5);
    painter = window.setInterval(paint, 500);
    document.body.append(video);
    await video.play();
    return true;
  } catch {
    stopVideo();
    return false;
  }
}

function stopVideo(): void {
  clearInterval(painter);
  (video?.srcObject as MediaStream | null)?.getTracks().forEach((t) => t.stop());
  video?.remove();
  video = null;
}

/** Call from a tap. Resolves to true only if one of the two methods is running. */
export async function keepScreenOn(): Promise<boolean> {
  wanted = true;
  return (await takeLock()) || (await playVideo());
}

export function releaseScreen(): void {
  wanted = false;
  void lock?.release().catch(() => {});
  lock = null;
  stopVideo();
}

// The browser drops the lock and may pause the video while the page is hidden.
document.addEventListener("visibilitychange", () => {
  if (!wanted || document.visibilityState !== "visible") return;
  if (video) void video.play().catch(() => {});
  else void takeLock();
});
