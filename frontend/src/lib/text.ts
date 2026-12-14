/** Append a recognised sign to the sentence. Single characters join directly; words get spaces. */
export function appendSign(text: string, label: string): string {
  if (!label) return text;
  if (label.length === 1) return text + label;
  const sep = text === "" || text.endsWith(" ") ? "" : " ";
  return `${text}${sep}${label} `;
}

export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fall through to legacy path */
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}
