"""Which files hold passwords, keys or access tokens, judged by their names. x-sched leaves them behind when it sends code or inputs.

`is_secret` is certain. `looks_secret` is a guess, so a user who names such a file can send it with the code of a job."""
from __future__ import annotations

import os
import re

BACKUP = re.compile(r'(~|\.(bak|backup|old|orig|save|sw[a-p]|\d+))+$', re.I)      # `.env~` and `server.key.bak` hold what the originals held
_SECRET = re.compile(r'(^|/)(\.(ssh|gnupg|aws|azure|oci|kube|docker|secrets|envs|xkernel)|\.config/(gh|gcloud|rclone)|\.cache/huggingface)(/|$)|'
                    r'(^|/)(\.env(rc|(?![a-z])(?![^/]*(example|sample|template|dist)$)[^/]*)|[._]netrc|\.(npmrc|pypirc|boto|pgpass|my\.cnf|htpasswd|'
                    r's3cfg|databrickscfg|dockercfg|git-credentials|mcp\.json)|\.claude/settings\.local\.json|\.[^/]*_history|(kaggle|auth)\.json|kubeconfig|rclone\.conf|'
                    r'id_(rsa|dsa|ecdsa|ed25519)[^/]*|[^/]*\.(pem|p12|pfx|ppk|jks|keystore|key|tfvars|tfstate(\.[^/]*)?))$', re.I)
SOURCE_EXT = ('.py', '.pyi', '.pyx', '.ipynb', '.sh', '.md', '.rst', '.c', '.cc', '.cpp', '.cu', '.h', '.hpp', '.js', '.ts', '.tsx', '.go', '.rs', '.java', '.jl', '.r')
_PLAIN_EXT = ('', '.json', '.txt', '.yaml', '.yml', '.toml', '.ini', '.cfg', '.conf', '.csv', '.env', '.xml', '.properties')
_DATA_EXT = ('.dat', '.pkl', '.pickle')                            # `token.pickle` and `cookies.pkl`, but not `tokens.pkl` and `video_keys.pkl`
_WORDS = frozenset('secret secrets credential credentials password passwords passwd apikey apikeys serviceaccount cookies'.split())
_NOT_KEYS = frozenset('primary foreign sort partition group answer hash cache lookup index join map'.split())                # sort_key.json
# `token` can be a word of a language model or a password. What is before or after it tells: `eos_token`, `hf_token`, `token-prod`.
_NOT_TOKENS = frozenset('max min num n eos bos pad unk mask sep cls stop start end special added new extra reserved image audio video text '
                        'visual vocab word prompt total bad forced suppress begin per next last first single multi '
                        'class patch register query latent action object'.split())
_WITH_TOKENS = frozenset('hf huggingface wandb comet neptune kaggle github gh gitlab git openai anthropic claude gemini google gcp aws azure slack discord '
                         'telegram bot npm pypi docker api access auth oauth refresh bearer jwt session login user my admin account service stored private '
                         'personal prod production staging dev deploy file old backup copy'.split())


def _access_token(words: list[str], data: bool) -> bool:
    for i, word in enumerate(words):
        if (m := re.fullmatch(r'([a-z]*?)token(s?)(\d*)', word)) and not (m[2] and data):      # `hf_token`, `hftoken`, `api_tokens`, `access_token2`
            before, after = m[1] or ''.join(words[max(i - 1, 0):i]), ''.join(words[i + 1:i + 2])
            alone = not after and not (m[2] and (before or m[3]))                              # `token`, `my_token`, `tokens`, but not `train_tokens`
            if before not in _NOT_TOKENS and (alone or {before, after} & _WITH_TOKENS or not m[2] and not data and re.fullmatch(r'v?\d+', after)):
                return True
    return False


def is_secret(rel: str) -> bool:
    """Whether a name is one that only files with passwords, keys or tokens have."""
    return bool(_SECRET.search(BACKUP.sub('', rel)))


def looks_secret(rel: str) -> bool:
    """Whether a name suggests a password, key or token. Source code does not count, nor do settings such as `eos_token.json`."""
    *dirs, name = BACKUP.sub('', rel.lower()).split('/')
    stem, ext = os.path.splitext(name.lstrip('.'))
    if ext in SOURCE_EXT or name in ('tokens', 'tokens.txt'):      # a vocabulary
        return False
    if ext == '.token' or ext[1:] in _WITH_TOKENS:                 # `github.token`, `token.prod`
        stem, ext = stem + ext, ''
    words, *folders = [re.split(r'[-_. ]+', part.strip('.')) for part in (stem, *dirs)]
    last, before, data = words[-1], words[-2] if len(words) > 1 else '', ext in _DATA_EXT
    return bool({'secret', 'secrets', 'keys', 'private', 'credentials'}.intersection(dirs) or (data or ext in _PLAIN_EXT) and (
        ext == '.env' or _WORDS.intersection(words) or last == 'cookie' or {'service', 'account'} <= set(words)
        or last in ('key', 'keys') and before not in _NOT_KEYS and not data
        or _access_token(words, data) or any(_access_token(folder, data) for folder in folders if folder != ['tokens'])))
