/**
 * Checks on a photo before it is sent, so a wrong file gets a friendly
 * message at once. The service checks again and has the last word: its
 * limits are settings (OHMSIGHT_API_MAX_UPLOAD_MB), and these mirror their
 * defaults.
 */

/** The image types the service reads. */
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];

/** For the file picker's accept attribute. */
export const ACCEPT = ACCEPTED_TYPES.join(',');

/** The service's default upload limit, in MB of 1024 × 1024 bytes. */
export const MAX_UPLOAD_MB = 8;

const MB = 1024 * 1024;

/** Names of other image types, for the message. */
const TYPE_NAMES: Record<string, string> = {
  'image/avif': 'AVIF',
  'image/bmp': 'BMP',
  'image/gif': 'GIF',
  'image/heic': 'HEIC',
  'image/heif': 'HEIF',
  'image/svg+xml': 'SVG',
  'image/tiff': 'TIFF',
};

/** A size in MB, with one decimal, as the message shows it. */
export function formatMegabytes(bytes: number): string {
  return `${(bytes / MB).toFixed(1)} MB`;
}

/**
 * Why a file cannot be sent, in words; null if it can. A file with no type
 * is let through when its name ends in .jpg, .jpeg, .png or .webp: the
 * service tells the kind from the file's first bytes.
 */
export function checkPhoto(
  file: File,
  maxMegabytes: number = MAX_UPLOAD_MB,
): string | null {
  const accepted =
    ACCEPTED_TYPES.includes(file.type) ||
    (file.type === '' && /\.(jpe?g|png|webp)$/i.test(file.name));
  if (!accepted) {
    if (file.type.startsWith('image/')) {
      const kind = TYPE_NAMES[file.type] ?? file.type.slice(6).toUpperCase();
      return `OhmSight reads JPEG, PNG and WebP photos, and this one is ${kind}. Save it as a JPEG, or take a screenshot of it.`;
    }
    return `“${file.name}” is not a photo. Choose a JPEG, PNG or WebP image of a resistor.`;
  }
  if (file.size === 0) {
    return `“${file.name}” is empty. Choose another photo.`;
  }
  if (file.size > maxMegabytes * MB) {
    return `This photo is ${formatMegabytes(file.size)}, and the limit is ${maxMegabytes} MB. Choose a smaller photo, or take a screenshot of it.`;
  }
  return null;
}
