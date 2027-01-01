/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "export", // plain files, served by the FastAPI backend (see run_app.py)
  distDir: process.env.NODE_ENV === "production" ? "../site" : ".next",
  trailingSlash: true,
  images: { unoptimized: true },
};
export default nextConfig;
