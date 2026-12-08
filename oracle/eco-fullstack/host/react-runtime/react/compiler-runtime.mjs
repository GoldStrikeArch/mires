import { __useMemoCache } from "./index.mjs";

export function c(size) {
  return __useMemoCache(size);
}
