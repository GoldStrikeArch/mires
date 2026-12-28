//! `cargo-mires` — Cargo subcommand, `RUSTC_WRAPPER`, and toolchain manager for Mires.

mod add;
mod archive;
mod bindgen;
mod build_cmd;
mod cargo_config;
mod cli;
mod compile;
mod daemon_client;
mod doctor;
mod error;
mod link;
mod metadata;
mod npm;
mod patch;
mod scaffold;
mod sysroot;
mod sysroot_build;
mod test_cmd;
mod toolchain;
mod types_cmd;
mod util;
mod watch;
mod wrapper;

use std::env;
use std::process::ExitCode;

use cli::Command;

fn main() -> ExitCode {
    // Dual/triple role binary:
    // 1. Link wrapper (`MIRES_LINK_BIN`) for `cargo mires test` binaries to root & export `main()`.
    if env::var_os(wrapper::ENV_LINK_WRAPPER).as_deref() == Some(std::ffi::OsStr::new("1")) {
        return wrapper::run_link_wrapper();
    }
    // 2. `RUSTC_WRAPPER` invoked by Cargo during `build`, `check`, and `test`.
    if env::var_os(wrapper::ENV_WRAPPER_ACTIVE).as_deref() == Some(std::ffi::OsStr::new("1")) {
        return wrapper::run();
    }

    let command = match cli::parse_args(env::args_os()) {
        Ok(cmd) => cmd,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("run `cargo mires --help` for usage");
            return ExitCode::from(2);
        }
    };

    let result = match command {
        Command::Help(topic) => {
            print!("{}", cli::help_text(topic.as_deref()));
            return ExitCode::SUCCESS;
        }
        Command::Version => {
            println!("{}", cli::version_text());
            return ExitCode::SUCCESS;
        }
        Command::Build(opts) => build_cmd::run_build(&opts),
        Command::Pack(opts) => build_cmd::run_pack(&opts),
        Command::Check(opts) => build_cmd::run_check(&opts),
        Command::Compile(opts) => compile::run_compile(&opts),
        Command::Link(opts) => link::run_link(&opts),
        Command::Test(opts) => test_cmd::run_test(&opts),
        Command::Watch(opts) => watch::run(&opts),
        Command::Sysroot(opts) => sysroot::run_sysroot_cmd(&opts),
        Command::Setup(opts) => toolchain::run_setup_cmd(&opts),
        Command::Toolchain(cmd) => toolchain::run_toolchain_cmd(&cmd),
        Command::Bindgen(opts) => bindgen::run_bindgen(&opts),
        Command::Scaffold(opts) => scaffold::run(&opts),
        Command::Add(opts) => add::run(&opts),
        Command::Types(opts) => types_cmd::run(&opts),
        Command::Doctor(opts) => doctor::run_doctor(&opts),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            if let Some(code) = err.code() {
                eprintln!("error[{code}]: {err}");
            } else {
                eprintln!("error: {err}");
            }
            ExitCode::FAILURE
        }
    }
}
