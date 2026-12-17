#!/usr/bin/env node
import { fileURLToPath } from 'node:url'
import { buildFingerprint } from '../../tools/build-fingerprint-rust.mjs'

await buildFingerprint(fileURLToPath(new URL('../', import.meta.url)))
