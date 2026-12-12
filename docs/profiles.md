# Profiles and module configuration

Profiles are loaded from `~/.config/kinetic/config.json`, honoring
`$XDG_CONFIG_HOME`. The application creates the directory and file only when a
profile is explicitly selected or configuration is saved. The built-in
profiles are Desktop, Gaming, Media, Discord, and Custom. Each profile records
its preferred mode, cursor preset, tracking-module toggles, and desktop input
setting.

List profiles without changing the active selection:

```sh
uv run kinetic --list-profiles
```

Select and persist a profile:

```sh
uv run kinetic --profile Gaming
uv run kinetic --profile Discord --dry-run
```

Built-in profiles leave desktop input disabled by default. `--enable-desktop-control`
is an explicit opt-in for a selected profile. Running the legacy CLI without
`--profile` preserves its previous control behavior. A GUI session must always
start with desktop input disabled and require a separate user action to enable
it.

Hand, body, face, reaction, and virtual-camera module switches are separate
settings in the profile schema. This Phase 1 build implements hand, body and
optional face tracking. The shared frame stream and reaction/virtual-camera
contracts are documented in [reactions-architecture.md](reactions-architecture.md);
the compositor and output switches remain unimplemented until the next phase.
