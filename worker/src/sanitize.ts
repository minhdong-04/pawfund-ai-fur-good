/**
 * Campaign text sanitization: blocks external URLs and personal bank-transfer details
 * to reduce scam and off-platform diversion risk.
 */

const URL_PATTERN =
  /(https?:\/\/|www\.|\b[a-z0-9-]+\.(com|org|net|my|io|co|me|ly|gg|xyz)\b|bit\.ly|tinyurl)/i;

const BANK_KEYWORD_PATTERN =
  /\b(maybank|cimb|public\s+bank|rhb|hong\s+leong|ambank|bank\s+islam|bsn|ocbc|uob|hsbc|affin|duitnow|tng|touch\s*'?n'?\s*go|iban|swift|bic|account\s*(no|num|number|#)|acct\s*(no|#)|transfer\s+to|bank\s+in|wire\s+transfer)\b/i;

// 10 to 16 digits (allowing spaces or hyphens) catches personal bank account numbers.
const ACCOUNT_DIGITS_PATTERN = /(?:\d[\s-]?){10,16}/;

export interface SanitizeResult {
  ok: boolean;
  reason?: string;
}

export function sanitizeCampaignText(text: string, fieldName: string): SanitizeResult {
  const trimmed = text.trim();
  if (!trimmed) {
    return { ok: false, reason: `${fieldName} cannot be empty.` };
  }
  if (URL_PATTERN.test(trimmed)) {
    return {
      ok: false,
      reason: `${fieldName} cannot contain external links or URLs.`,
    };
  }
  if (BANK_KEYWORD_PATTERN.test(trimmed) || ACCOUNT_DIGITS_PATTERN.test(trimmed)) {
    return {
      ok: false,
      reason: `${fieldName} cannot contain personal bank or transfer account details.`,
    };
  }
  return { ok: true };
}
