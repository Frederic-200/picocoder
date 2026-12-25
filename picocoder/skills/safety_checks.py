"""Known dangers in a plan step or in a file, found by code: the model writes them without noticing.

This list is short on purpose. A step that passes is not proven safe.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from picocoder.skills.plan import Step

_BROWSER_APP = re.compile(r"\b(?:angular|react|vue|svelte)\b|@angular/|\"(?:react|vue|svelte)\"", re.IGNORECASE)
_PRIVATE = re.compile(
    r"\b(?:own|private|only (?:you|me|the (?:owner|user))|(?:signed|logged)[- ]in|per[- ](?:user|account))\b", re.IGNORECASE
)
_NOT_DONE = re.compile(r"\b(?:never|not|don'?t|no|without|avoid|instead of|prevents?|block|refuse|reject|remove)\b", re.IGNORECASE)
_ON_SERVER = re.compile(
    r"github|\bCI\b|pipeline|lambda|backend|server[- ]?side|\bserver\b|(?:^|/)(?:server|api|backend|functions|lambda|infra)/|\.server\.", re.IGNORECASE
)
_REAL_KEY = re.compile(
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|\bsk_live_\w{8,}|\bgh[pousr]_\w{20,}|\bxox[abp]-[\w-]{10,}"
)
_AWS_KEYS = re.compile(r"AWS_SECRET_ACCESS_KEY|AWS_ACCESS_KEY_ID|secretAccessKey|accessKeyId|\bsecret access keys?\b|\bAWS secret|\bAWS credentials\b[^\n]{0,40}(?:\.env|environment|\bcode\b|\bfile)", re.IGNORECASE)
_OPEN_BUCKET = re.compile(
    r"public-read|BlockPublic\w+\W{1,4}false|delete-public-access-block|\bACL\W{1,4}public|--acl\s+public", re.IGNORECASE
)
_PUBLIC_DATA = re.compile(
    r"\bpublic(?:ly)?\b[^.\n]{0,40}\b(?:url|link|bucket|access|images?|photos?|files?|readable)\b"
    r"|\b(?:bucket|images?|photos?|files?)\b[^.\n]{0,25}\bpublic(?:ly)?\b", re.IGNORECASE,
)
_WEBSITE = re.compile(r"\bwebsite\b|\bhosting\b|\bdist\b|public (?:folder|directory)|(?:^|[\s`'\"/])public/", re.IGNORECASE)
_ALLOWS_ALL = re.compile(
    r"\"?Action\"?\s*:\s*\[?\s*[\"'](?:\*|s3:\*)[\"']|AdministratorAccess|AmazonS3FullAccess|allow read, write: if true", re.IGNORECASE
)
_SETTING = re.compile(r"^\s*(?:export\s+)?([A-Z][A-Z0-9_]*(?:SECRET|KEY|TOKEN|PASSWORD)[A-Z0-9_]*)[ \t]*=[ \t]*[\"']?([^\s\"'#<]{12,})", re.MULTILINE)

KEY_HELP = "Let the user sign in (such as a Cognito identity pool) or let a server create a short-lived upload link."
PUBLIC_HELP = "Keep the bucket private and use short-lived signed links."


AMPLIFY_FACTS = (
    "Facts: an app in the browser uses Cognito and S3 through the npm package aws-amplify (no other AWS package). "
    "src/main.ts calls Amplify.configure({ Auth: { Cognito: { userPoolId, userPoolClientId, identityPoolId, loginWith: { email: true } } }, "
    "Storage: { S3: { bucket, region } } }) from 'aws-amplify'. These IDs are not secret. Write them as text such as 'YOUR_USER_POOL_ID': the browser has no process.env and no import.meta.env. "
    "No AWS keys in the app. There is no Auth or Storage object. Copy these lines:\n"
    "import { signIn, signUp, signOut, getCurrentUser } from 'aws-amplify/auth';\n"
    "await signIn({ username: email, password }); await signUp({ username: email, password }); await signOut(); const user = await getCurrentUser();  // userId and username only\n"
    "import { uploadData, getUrl, list, remove } from 'aws-amplify/storage';\n"
    "await uploadData({ path: ({ identityId }) => `private/${identityId}/${file.name}`, data: file }).result;\n"
    "const { items } = await list({ path: ({ identityId }) => `private/${identityId}/` });  // items[0].path\n"
    "const { url } = await getUrl({ path: items[0].path });  // url.toString()\n"
    "await remove({ path: items[0].path });"
)


def facts(about: str) -> str:
    """What the model gets wrong every time about a technology that the user decided on."""
    return AMPLIFY_FACTS if _BROWSER_APP.search(about) and re.search(r"\bcognito\b", about, re.IGNORECASE) else ""


class SafetyCheck:
    """`about` is what the project says about itself: the description, the decisions and package.json."""

    def __init__(self, about: str):
        self.browser = bool(_BROWSER_APP.search(about))
        self.private = bool(_PRIVATE.search(about))

    def step(self, step: "Step") -> list[tuple[str, str]]:
        """(reason, the text it is about) for each danger. watch_out is left out: it names dangers to avoid them."""
        found = []
        for text in [step.title, *step.actions, step.check, *step.commands]:
            reason = self._text(text, is_command=text in step.commands)
            if reason:
                found.append((reason, text))
        return found

    def _text(self, text: str, is_command: bool) -> str:
        if _REAL_KEY.search(text):
            return "It contains what looks like a real key. Replace that key now if it is real, because it was written down."
        if not is_command and _NOT_DONE.search(text):
            return ""
        if self.browser and _AWS_KEYS.search(text) and not _ON_SERVER.search(text):
            return f"It gives AWS keys to an app that runs in the browser, where anyone can read them. {KEY_HELP}"
        return self._access(text)

    def _access(self, text: str) -> str:
        if _ALLOWS_ALL.search(text):
            return "It allows every action. Name only the actions and the bucket that are needed."
        if not _WEBSITE.search(text) and (_OPEN_BUCKET.search(text) or (self.private and _PUBLIC_DATA.search(text))):
            return f"It makes user data public, against what was decided. {PUBLIC_HELP}" if self.private else (
                f"It opens a bucket to everyone. {PUBLIC_HELP}")
        return ""

    def file(self, path: str, content: str) -> str:
        """Why this file must not be saved, or ""."""
        if _REAL_KEY.search(content) or _SETTING.search(content):
            return "It contains what looks like a real key or password. Use a name without a value."
        code = re.sub(r"(?m)^\s*(?://|#|\*|/\*).*$", "", content)  # a comment may explain the danger
        if self.browser and _AWS_KEYS.search(code) and not _ON_SERVER.search(path.replace("\\", "/")):
            return f"It uses AWS keys in an app that runs in the browser, where anyone can read them. {KEY_HELP}"
        if _ALLOWS_ALL.search(code) or _OPEN_BUCKET.search(code):
            return self._access(code)
        return ""
