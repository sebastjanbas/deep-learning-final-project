// Tokenize a document exactly like the Python tokenizer does in training:
//   tok(text, truncation=True, max_length=512)["input_ids"]  ->  <s> ... </s>, at most 512 ids
//
// transformers.js can truncate too, but it cuts off the final </s> token, so the model would see
// different input than in Python. Instead we tokenize the full text and truncate ourselves,
// keeping the first 511 ids and putting </s> back at the end. verify_tokenizer.mjs checks this.
export function encode(tokenizer, text, maxLength = 512) {
  const ids = Array.from(tokenizer(text).input_ids.data, Number);
  if (ids.length <= maxLength) return ids;

  const endToken = ids[ids.length - 1];   // </s>
  return [...ids.slice(0, maxLength - 1), endToken];
}
