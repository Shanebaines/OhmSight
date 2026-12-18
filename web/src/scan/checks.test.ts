import { describe, expect, it } from 'vitest';

import {
  ACCEPT,
  checkPhoto,
  formatMegabytes,
  MAX_UPLOAD_MB,
} from './checks.ts';

const MB = 1024 * 1024;

function file(name: string, type: string, size = 1000): File {
  const made = new File(['x'], name, { type });
  Object.defineProperty(made, 'size', { value: size });
  return made;
}

describe('checkPhoto', () => {
  it('lets JPEG, PNG and WebP photos through', () => {
    expect(checkPhoto(file('a.jpg', 'image/jpeg'))).toBeNull();
    expect(checkPhoto(file('a.png', 'image/png'))).toBeNull();
    expect(checkPhoto(file('a.webp', 'image/webp'))).toBeNull();
    expect(ACCEPT).toBe('image/jpeg,image/png,image/webp');
  });

  it('lets a file with no type through when its name says it is a photo', () => {
    expect(checkPhoto(file('scan.JPEG', ''))).toBeNull();
    expect(checkPhoto(file('notes', ''))).toMatch('is not a photo');
  });

  it('names other image kinds, and says what to do', () => {
    expect(checkPhoto(file('IMG_1.heic', 'image/heic'))).toBe(
      'OhmSight reads JPEG, PNG and WebP photos, and this one is HEIC. Save it as a JPEG, or take a screenshot of it.',
    );
    expect(checkPhoto(file('a.jxl', 'image/jxl'))).toMatch('this one is JXL.');
  });

  it('refuses a file that is not an image', () => {
    expect(checkPhoto(file('notes.pdf', 'application/pdf'))).toBe(
      '“notes.pdf” is not a photo. Choose a JPEG, PNG or WebP image of a resistor.',
    );
  });

  it('refuses an empty file and one over the limit', () => {
    expect(checkPhoto(file('a.jpg', 'image/jpeg', 0))).toBe(
      '“a.jpg” is empty. Choose another photo.',
    );
    expect(
      checkPhoto(file('a.jpg', 'image/jpeg', MAX_UPLOAD_MB * MB)),
    ).toBeNull();
    expect(checkPhoto(file('a.jpg', 'image/jpeg', 12.44 * MB))).toBe(
      'This photo is 12.4 MB, and the limit is 8 MB. Choose a smaller photo, or take a screenshot of it.',
    );
    expect(checkPhoto(file('a.jpg', 'image/jpeg', 3 * MB), 2)).toMatch(
      'the limit is 2 MB',
    );
  });

  it('writes sizes in MB of 1024 × 1024 bytes, as the service does', () => {
    expect(formatMegabytes(8 * MB)).toBe('8.0 MB');
  });
});
