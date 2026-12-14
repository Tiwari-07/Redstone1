import type { NormalizedLandmark } from "@mediapipe/tasks-vision";

export const NUM_LANDMARKS = 21;
export const VECTOR_LENGTH = 2 * NUM_LANDMARKS * 3; // 126

/** Pairs of landmark indices that form the hand skeleton. */
export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

/**
 * Flatten detected hands into 126 floats (2 hands x 21 landmarks x [x,y,z]),
 * zero-padded when fewer than two hands are visible. Hands are sorted left-to-right
 * by wrist x so slot order is stable regardless of MediaPipe's handedness label.
 */
export function toVector(hands: NormalizedLandmark[][]): number[] {
  const out = new Array<number>(VECTOR_LENGTH).fill(0);
  const sorted = [...hands].sort((a, b) => a[0].x - b[0].x).slice(0, 2);
  sorted.forEach((hand, h) => {
    hand.forEach((p, i) => {
      const o = (h * NUM_LANDMARKS + i) * 3;
      out[o] = p.x;
      out[o + 1] = p.y;
      out[o + 2] = p.z;
    });
  });
  return out;
}

export function drawHands(
  ctx: CanvasRenderingContext2D,
  hands: NormalizedLandmark[][],
  width: number,
  height: number,
) {
  ctx.clearRect(0, 0, width, height);
  const colors = ["#22d3ee", "#f472b6"];
  hands.forEach((hand, h) => {
    const color = colors[h % colors.length];
    ctx.lineWidth = 3;
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(hand[a].x * width, hand[a].y * height);
      ctx.lineTo(hand[b].x * width, hand[b].y * height);
    }
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    for (const p of hand) {
      ctx.beginPath();
      ctx.arc(p.x * width, p.y * height, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  });
}
