"""Local Qwen4 35B A3B Uncensored serving profile (Splash 1.7.7-frontier + RadixArk DFlash 2)."""
from dataclasses import dataclass
from pathlib import Path

TARGET_SHARD_NAMES = tuple(
    f'model-0000{i}-of-00007.safetensors' for i in range(1, 8)
)


@dataclass(frozen=True)
class Profile:
    lab: Path
    key: str = 'uncensored'
    kind: str = 'text'
    name: str = 'Qwen4 35B A3B Uncensored'
    api_id: str = 'qwen4-uncensored'
    magpie_provider: str = 'qwen4-local'
    source_repo: str = 'AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit'
    source_revision: str = 'eb5bbd49cd6fdd1474395e621c7ef3856ee22d3d'
    draft_repo: str = 'RadixArk/Qwen4-35B-A3B-Dflash2'
    draft_revision: str = 'cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7'
    port: int = 7871
    context_window: int = 1048576
    max_output_tokens: int = 32768
    default_thinking: str = 'off'
    thinking_token_budget: int = 2800
    thinking_end_text: str = '\nEnough analysis; write the final clean answer now.</think>'
    weights_mode: str = 'original'
    ple_memory: str = 'auto'
    backend: str = 'splash'
    splash_version: str = '1.7.7-frontier'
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
        return self.lab / 'runtime/qwen4-tail-effort.jinja'

    @property
    def assembly(self):
        return self.lab / 'splash-models/.selections/qwen4-35b-a3b-uncensored-mlx-ad-4bit'

    @property
    def target_dir(self):
        return self.lab / 'candidates/qwen4-atomic-mlx-ad-4bit'

    @property
    def target_shards(self):
        return tuple(self.target_dir / shard for shard in TARGET_SHARD_NAMES)

    @property
    def draft(self):
        return self.lab / 'candidates/qwen4-radixark-dflash2/model.safetensors'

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
            *self.target_shards,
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
        '--ple-memory', profile.ple_memory,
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
                off='none', minimal='low', low='low', medium='low',
                high='high', xhigh='xhigh', max='xhigh',
            ),
        }],
    }
