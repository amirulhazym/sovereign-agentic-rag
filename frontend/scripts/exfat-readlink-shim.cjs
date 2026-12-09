"use strict";

/**
 * Windows exFAT compatibility shim for Next.js webpack & @vercel/nft builds.
 *
 * On Windows exFAT volumes, libuv maps ERROR_INVALID_FUNCTION from `readlink()`
 * on regular files to `EISDIR` instead of `EINVAL`. Webpack and @vercel/nft treat
 * `EINVAL` as "regular file (not a symlink)" and crash on `EISDIR`.
 * No-op on Linux/macOS/Docker.
 */
if (process.platform === "win32") {
  const fs = require("node:fs");

  const normalizeErr = (err) => {
    if (err && err.code === "EISDIR") {
      err.code = "EINVAL";
      err.errno = -4071;
    }
    return err;
  };

  const origReadlink = fs.readlink.bind(fs);
  fs.readlink = (...args) => {
    const cb = args[args.length - 1];
    if (typeof cb === "function") {
      args[args.length - 1] = (err, linkString) => cb(normalizeErr(err), linkString);
    }
    return origReadlink(...args);
  };

  const origReadlinkSync = fs.readlinkSync.bind(fs);
  fs.readlinkSync = (...args) => {
    try {
      return origReadlinkSync(...args);
    } catch (err) {
      throw normalizeErr(err);
    }
  };

  const origPromisesReadlink = fs.promises.readlink.bind(fs.promises);
  fs.promises.readlink = async (...args) => {
    try {
      return await origPromisesReadlink(...args);
    } catch (err) {
      throw normalizeErr(err);
    }
  };
}
