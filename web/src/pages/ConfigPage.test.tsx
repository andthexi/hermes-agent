// @vitest-environment jsdom
import { act, useState, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ProfileContext } from "@/contexts/profile-context";

const calls = vi.hoisted(() => ({
  getConfig: vi.fn(), getConfigSource: vi.fn(), getSchema: vi.fn(), getDefaults: vi.fn(),
  getConfigRaw: vi.fn(), getStatus: vi.fn(), saveConfig: vi.fn(), saveConfigRaw: vi.fn(),
}));
vi.mock("@/lib/api", () => ({ api: calls }));
vi.mock("@/plugins", () => ({ PluginSlot: () => null }));
let root: Root | undefined;
let container: HTMLDivElement;
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

async function flush() {
  await act(async () => {
    for (let i = 0; i < 8; i += 1) await Promise.resolve();
  });
}

function Harness({ children }: { children: ReactNode }) {
  const [profile, setProfile] = useState("alpha");
  return (
    <ProfileContext.Provider value={{ currentProfile: "default", profile, profiles: [], setProfile }}>
      <button onClick={() => setProfile("beta")}>Switch profile</button>
      {children}
    </ProfileContext.Provider>
  );
}

beforeEach(() => {
  Object.values(calls).forEach(mock => mock.mockReset());
  calls.getSchema.mockResolvedValue({ fields: { probe: { type: "text", category: "general" } }, category_order: ["general"] });
  calls.getDefaults.mockResolvedValue({});
  calls.getConfigRaw.mockResolvedValue({ yaml: "probe: alpha\n", path: "temp/config.yaml" });
  calls.getStatus.mockResolvedValue({ config_path: "temp/config.yaml" });
  calls.getConfigSource.mockResolvedValue({ model: { default: "${MODEL}", provider: "fixture" } });
  calls.saveConfig.mockResolvedValue({ ok: true });
});
afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
  vi.restoreAllMocks();
});

async function renderPage() {
  const [{ default: ConfigPage }, { I18nProvider }, { PageHeaderProvider }] = await Promise.all([
    import("./ConfigPage"), import("@/i18n"), import("@/contexts/PageHeaderProvider"),
  ]);
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => root!.render(
    <I18nProvider><MemoryRouter><Harness><PageHeaderProvider pluginTabs={[]}>
      <ConfigPage />
    </PageHeaderProvider></Harness></MemoryRouter></I18nProvider>,
  ));
  await flush();
}

it("ignores delayed old-profile reads and saves only the new profile's values", async () => {
  let resolveAlpha!: (value: Record<string, unknown>) => void;
  const alpha = new Promise<Record<string, unknown>>(resolve => { resolveAlpha = resolve; });
  calls.getConfig.mockImplementation(profile => profile === "beta" ? Promise.resolve({ probe: "beta" }) : alpha);
  await renderPage();
  const switchButton = Array.from(container.querySelectorAll("button")).find(button => button.textContent === "Switch profile");
  if (!switchButton) throw new Error("profile switch missing");
  await act(async () => switchButton.click());
  await flush();
  await act(async () => resolveAlpha({ probe: "alpha" }));
  await flush();
  expect(calls.getConfig).toHaveBeenCalledWith("beta");
  expect(calls.getSchema).toHaveBeenCalledWith("beta");
  expect(container.querySelector("textarea")?.value).toBe("beta");
  const save = Array.from(container.querySelectorAll("button")).find(button => button.textContent?.trim() === "Save");
  if (!save) throw new Error("save missing");
  await act(async () => save.click());
  await flush();
  expect(calls.saveConfig).toHaveBeenCalledWith({ probe: "beta" }, "beta");
});

it.each(["null", "[]", '"text"', "42"])("rejects non-object JSON imports: %s", async (json) => {
  calls.getConfig.mockResolvedValue({ probe: "original" });
  await renderPage();
  const input = container.querySelector<HTMLInputElement>('input[type="file"]');
  if (!input) throw new Error("import input missing");
  const file = new File([json], "settings.json", { type: "application/json" });
  Object.defineProperty(input, "files", { configurable: true, value: [file] });
  await act(async () => {
    const loaded = new Promise<void>(resolve => {
      const nativeRead = FileReader.prototype.readAsText;
      vi.spyOn(FileReader.prototype, "readAsText").mockImplementation(function (this: FileReader, blob) {
        this.addEventListener("loadend", () => resolve(), { once: true });
        nativeRead.call(this, blob);
      });
    });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await loaded;
  });
  await flush();
  expect(container.querySelector("textarea")?.value).toBe("original");
  const save = Array.from(container.querySelectorAll("button")).find(button => button.textContent?.trim() === "Save");
  if (!save) throw new Error("save missing");
  await act(async () => save.click());
  await flush();
  expect(calls.saveConfig).toHaveBeenCalledWith({ probe: "original" }, "alpha");
});

it("exports exact raw source instead of merged transformed settings", async () => {
  calls.getConfig.mockResolvedValue({ probe: "effective", model: "expanded" });
  URL.createObjectURL = vi.fn(() => "blob:fixture");
  URL.revokeObjectURL = vi.fn();
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  await renderPage();
  const button = container.querySelector(".lucide-download")?.closest("button");
  if (!button) throw new Error("export missing");
  await act(async () => button.click());
  await flush();
  expect(calls.getConfigSource).toHaveBeenCalledExactlyOnceWith("alpha");
});
