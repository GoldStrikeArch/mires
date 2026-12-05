fn main() {
    mires_build::SingleFile::new("client/app.rs")
        .profile(mires_build::Profile::ReleaseSpeed)
        .output_name("client.js")
        .build()
        .expect("compile the framework-independent Rust client");
}
