use zed_extension_api::{self as zed, settings::LspSettings, LanguageServerId, Result};

/// Zed WebAssembly extension for Zest (`.zest`).
///
/// Launches the compiler's built-in `zest lsp` server for `Zest` buffers,
/// honoring optional `lsp.zest-lsp.binary` overrides in Zed's `settings.json`.
struct ZestExtension;

impl zed::Extension for ZestExtension {
    fn new() -> Self {
        Self
    }

    /// Resolves the `zest` executable and arguments (`["lsp"]` by default) for
    /// `zest-lsp`. Explicit `lsp.zest-lsp.binary.{path,arguments,env}` settings
    /// take precedence over `PATH` discovery via `worktree.which("zest")`.
    fn language_server_command(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<zed::Command> {
        let lsp_settings = LspSettings::for_worktree(language_server_id.as_ref(), worktree).ok();
        let binary = lsp_settings.as_ref().and_then(|s| s.binary.as_ref());

        let command = binary
            .and_then(|b| b.path.clone())
            .or_else(|| worktree.which("zest"))
            .ok_or_else(|| {
                "zest binary not found on PATH; install `zest` or set `lsp.zest-lsp.binary.path` in Zed settings.json"
                    .to_string()
            })?;

        let args = binary
            .and_then(|b| b.arguments.clone())
            .unwrap_or_else(|| vec!["lsp".to_string()]);

        let (platform, _) = zed::current_platform();
        let mut env = match platform {
            zed::Os::Mac | zed::Os::Linux => worktree.shell_env(),
            zed::Os::Windows => Vec::new(),
        };
        if let Some(extra_env) = binary.and_then(|b| b.env.as_ref()) {
            for (k, v) in extra_env {
                env.push((k.clone(), v.clone()));
            }
        }

        Ok(zed::Command { command, args, env })
    }
}

zed::register_extension!(ZestExtension);
