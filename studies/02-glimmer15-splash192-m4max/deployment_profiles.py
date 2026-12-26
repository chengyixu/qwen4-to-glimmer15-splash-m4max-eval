"""Local Muse Glimmer 1.5 30B Uncensored serving profile (Splash 1.9.2 + Meta INT4 DFlash 2 + q4_gs32_zpf16 KV)."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    lab: Path
    key: str = 'uncensored'
    kind: str = 'text'
    name: str = 'Muse Glimmer 1.5 30B Uncensored'
    api_id: str = 'glimmer-1.5-uncensored'
    magpie_provider: str = 'glimmer-local'
    source_repo: str = 'AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF'
    source_file: str = 'Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf'
    mmproj_file: str = 'mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf'
    source_revision: str = 'e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2'
    draft_repo: str = 'meta-models/Muse-Glimmer-1.5-30B-INT4-assistant'
    draft_revision: str = '1966a87abdb368b106ae19d1382667ecf6d0b928'
    port: int = 7871
    context_window: int = 1048576
    max_output_tokens: int = 32768
    default_thinking: str = 'off'
    thinking_token_budget: int = 2800
    thinking_end_text: str = '\nEnough analysis; write the final clean answer now.<|eom|>'
    weights_mode: str = 'original'
    kv_format: str = 'q4_gs32_zpf16'
    backend: str = 'splash'
    splash_version: str = '1.9.2'
    idle_release: str = '10m'
    max_cache_disk: str = '8G'

    @property
    def splash_dir(self):
        return self.lab / f'runtime/splash-{self.splash_version}'

    @property
    def executable(self):
        return self.splash_dir / 'python/bin/python3'

    @property
    def engine(self):
        return self.splash_dir / 'engine/splash'

    @property
    def chat_template(self):
        return self.lab / 'runtime/glimmer15-tail-effort.jinja'

    @property
    def assembly(self):
        return self.lab / 'splash-models/.selections/muse-glimmer-1.5-30b-uncensored'

    @property
    def target_dir(self):
        return self.lab / 'candidates/glimmer15-atomic-gguf'

    @property
    def target_file(self):
        return self.target_dir / self.source_file

    @property
    def mmproj(self):
        return self.target_dir / self.mmproj_file

    @property
    def draft(self):
        return self.lab / 'candidates/glimmer15-meta-int4-dflash2/model.safetensors'

    @property
    def credential_file(self):
        return self.lab / 'deployment-state/api-key'

    @property
    def prefix_cache_dir(self):
        return self.lab / 'deployment-state/splash-prefix-cache'

    @property
    def required_paths(self):
        return (
            self.executable,
            self.engine,
            self.chat_template,
            self.assembly,
            self.assembly / 'model.json',
            self.target_file,
            self.mmproj,
            self.draft,
        )


def profiles(home: Path | None = None):
    p = Profile((home or Path.home()) / 'Models/real-agent-lab')
    return {p.key: p}


def server_options(profile: Profile):
    return [
        '--host', '127.0.0.1',
        '--port', str(profile.port),
        '--served-model-name', profile.api_id,
        '--announce-served-name',
        '--no-webui',
    ]


def inference_options(profile: Profile, *, cache_dir: Path | None = None):
    return [
        '--max-context', str(profile.context_window),
        '--max-concurrent-requests', '1',
        '--weights', profile.weights_mode,
        '--kv-format', profile.kv_format,
        '--verify-rows', 'auto',
        '--default-reasoning-effort', 'none',
        '--chat-template-file', str(profile.chat_template),
        '--thinking-token-budget', str(profile.thinking_token_budget),
        '--thinking-end-text', profile.thinking_end_text,
        '--idle-release', profile.idle_release,
        '--max-cache-disk', profile.max_cache_disk,
        '--persistent-cache',
        '--cache-dir', str(cache_dir or profile.prefix_cache_dir),
    ]


def command(profile: Profile, *, cache_dir: Path | None = None):
    return [
        str(profile.executable), '-m', 'server.server',
        str(profile.assembly),
        '--model', profile.source_repo,
        '--binary', str(profile.engine),
        *server_options(profile),
        *inference_options(profile, cache_dir=cache_dir),
    ]


def pi_payload(profile: Profile, credential: str):
    return {
        'name': profile.name, 'api': 'openai-completions', 'apiKey': credential,
        'baseUrl': f'http://127.0.0.1:{profile.port}/v1',
        'compat': {'supportsDeveloperRole': False, 'supportsReasoningEffort': True},
        'models': [{
            'id': profile.api_id, 'name': profile.name, 'reasoning': True,
            'input': ['text', 'image'], 'contextWindow': profile.context_window,
            'maxTokens': profile.max_output_tokens,
            'cost': dict(input=0, output=0, cacheRead=0, cacheWrite=0),
            'thinkingLevelMap': dict(
                off='none', minimal='low', low='low', medium='medium',
                high='high', xhigh='xhigh', max='xhigh',
            ),
        }],
    }
