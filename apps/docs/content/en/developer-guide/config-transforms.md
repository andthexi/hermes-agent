---
title: Root-home configuration hooks
description: Operator-owned shared configuration with profile-bound load/save hooks and declared-file caching.
---

# Root-home configuration hooks

Hermes optionally loads one operator-controlled Python package at
`<root Hermes home>/config_transforms/__init__.py`. The native `HomeLayout` root
resolver owns this location, including custom installation roots and named
profiles. Profiles share the source, not module state or cached config.
No plugin manifest, catalog lookup, `plugins.enabled` entry or `register(ctx)`
call is required. This is trusted local operator code, not a plugin isolation
escape hatch.

## Capability and migration

`hermes_cli.config_transforms.CONFIG_TRANSFORMS_VERSION` is **2**. It identifies
this breaking replacement: fixed root-home source, selected-profile load
context, and protected raw/preserve save context. Version 1's plugin-discovered
configuration callbacks, ordered adapters and application-host transform RPC
are retired. Ordinary plugin registration, discovery and isolation are unchanged.

An installer delivering these hooks must require exactly version 2 before
retiring old customization, publishing the root package link or activating the
replacement runtime. Install the operator package before starting that runtime;
a missing root package is intentionally an optional no-op. Do not interpret
version 1 as supporting these hooks. This capability is not a defaults-YAML
schema version or a plugin-host wire-protocol version.

## Package contract

```python
CONFIG_TRANSFORM_WATCH_FILES = ["./defaults.yaml", "~/.config/example/shared.json"]


def transform_config_load(config, *, context):
    # context["profile"] is "default" or the owning named profile.
    return config


def transform_config_save(config, *, context):
    # context contains profile, raw_config, preserve_keys and caller_preserve_keys.
    return config
```

Each function is optional and synchronous. Input and output are detached dicts.
A present noncallable export, non-dict result, coroutine, import failure or
callback exception aborts the operation without publishing partial output or
writing a partial config. Root absence skips hooks; an explicitly present broken
or unreadable deployment link fails instead of silently dropping shared policy.
Hooks must keep imports bootstrap-safe. Nested config reads during preparation
see the owning raw bootstrap layer, not a recursively transformed config.

Load runs before native normalization, environment expansion, managed authority
and (for MERGED reads) builtin-default merging. EFFECTIVE reads keep their
no-builtin-default semantics. RAW reads, exports and protected write bases stay
untransformed. Native safe/ignored config, frozen workers, suppressed discovery
and updater/recovery bypasses remain in force. Deleted profile homes are not
recreated by the runner.

Save runs before native merge/rebase, normalization, template preservation,
default stripping and atomic persistence. `context["raw_config"]` is a detached
read of the protected on-disk base. `context["preserve_keys"]` contains its native
raw leaf paths plus the caller's explicit preservation paths, represented as a
set of tuples. `context["caller_preserve_keys"]` is a separate detached set of the
caller's natively normalized tuple paths **before** that union. With no caller
paths it is empty; paths present only in the raw document do not enter it.
For example, an existing raw list path appears in `preserve_keys` both for an
ordinary roundtrip and when the caller explicitly preserves that list. Only the
explicit call includes it in `caller_preserve_keys`. This is preservation
provenance, not automatic edit detection or a universal edit mask. A save
hook should compact inherited contributions without discarding explicit edits or
persisting expanded shared credentials. Hermes retains its native unreadable,
failed/empty-read, managed-key and transaction protections. Save callbacks are
not automatically retried after execution begins. Raw/keyed/grouped writers and
manual YAML edits do not run save hooks.

## Code lifecycle and data caching

Application code is imported once per owning profile/process lifecycle. Installing,
editing or repointing the package requires an **explicit Hermes restart**.
Changing a data file does not. There is no hook-code hot reload, new callback
cancellation framework or dedicated application hook timeout.

`CONFIG_TRANSFORM_WATCH_FILES` is an optional complete list of additional file
inputs. Relative paths resolve against the loaded package directory; `~` uses
the operator's home. Paths name files, not glob patterns or directory scans.
`[]` declares no additional file inputs. A missing/invalid declaration or an
unavailable non-file input leaves output uncached with a diagnostic. A declared
missing file is tracked so its later creation invalidates the result. Hooks with
undeclared time, network, environment or hidden-state inputs must not opt in.

Cache entries retain the owning home/backend/view/read policy, user and managed
versions, loaded code generation, declared file versions and referenced native
environment values. Warm hits check only retained known inputs: no plugin scan,
module preparation, host probe/RPC or callback is needed. Native
`file_cache_version` handles racy timestamps and atomic replacements. Captured
inputs are checked before transformed publication; failed/recovered reads do
not become successful cache entries. Readonly/deepcopy ownership and
`backup=False` obligations are unchanged.

A successfully parsed empty mapping (`{}`) can carry root-derived policy. After
such a successful root load, both MERGED and EFFECTIVE recovery reapply that
policy when the user file becomes malformed, while keeping the failed-read
marker and leaving recovery uncached. Private last-good provenance records the
owning backend/home and loaded code lifecycle, not another expanded config or
secret store. Blank, missing, non-mapping, no-hook and failed reads are not
promoted into successful empty-mapping provenance. Native empty-read save guards,
verified raw backups and readonly/no-backup obligations remain unchanged.

## PM and early secrets

Early secret-source selection uses the same root load hook before native
expansion and managed overlay; a config read alone does not execute configured
secret commands. Existing secret hydration and raw publication checks remain
responsible for fetching and publishing values.

PM recomputes dependency selection from its explicit raw proposal and the known
root source, without caching application/staged decisions or importing staged
plugin code as configuration. Module/namespace lifetime is composition-local,
not the application's cached module or registered plugin host. PM preserves the
isolation mode selected by the original raw plus managed policy. A bound local
caller is routed using native scope semantics: the target agent, home and empty
secret provenance agree, while the caller's actor, owner and administration
policy are retained. Same-profile turn re-entry keeps its session and fence.
Native hosted-to-local routing refusal propagates before package preparation or
host dispatch, including when the optional package is absent. An unbound caller
remains unbound; no default-authority scope is minted. Absence checks construct
no profile state or launch snapshot.

In-process execution retains the existing ambient process-environment behavior
without hydrating profile environment state or inheriting caller profile
secrets. Native terminal policy construction is deferred. Host mode uses a
disposable credential-minimized child, an explicit empty secret scope and the
existing literal/managed native launcher policy, hello and teardown limits. Launcher `${VAR}` references cannot acquire ambient/profile credentials.
No application-host credential fallback is provided.

## MCP enabled overrides

Config-backed MCP enabled edits validate the owning effective server but persist
through `save_config` using a protected raw base, preserving
`("mcp_servers", server_name, "enabled")` explicitly. The boolean is written
explicitly, including an enable equal to an inherited default; legacy `disabled`
is removed. An inherited shared server can therefore leave only its enabled
override in profile YAML when the operator save hook compacts it. The raw
transaction preserves sibling settings and avoids reintroducing a removed
legacy flag through a partial merge. Plugin-backed MCP overrides retain their
existing native path. Connections, OAuth, SDK and transport semantics are
unchanged.
