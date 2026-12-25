//! Sign in with ChatGPT: registers ferrite with the user's account in the
//! browser and keeps the tokens fresh.
//! <https://developers.openai.com/siwc/token-sharing-open-source/sign-in>

use crate::store;
use anyhow::{Context, Result, bail, ensure};
use aws_lc_rs::signature::{RSA_PKCS1_2048_8192_SHA256, RsaPublicKeyComponents};
use aws_lc_rs::{digest, rand};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD as BASE64};
use reqwest::Url;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

/// What a client that has no ID of its own registers with.
const REGISTRATION_ID: &str = "dynamic_agent_client";
const RESOURCE: &str = "https://api.openai.com/v1";
const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
const SCOPES: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
const CALLBACK_PATH: &str = "/auth/callback";
/// Renew tokens this many seconds before they expire.
const EARLY: u64 = 120;
const SIGNED_OUT: &str = "not signed in to ChatGPT; use /login";

#[derive(Clone)]
pub struct Auth {
    http: reqwest::Client,
    issuer: String,
    path: PathBuf,
}

#[derive(Default, Serialize, Deserialize)]
struct Saved {
    /// Names this computer to OpenAI. Kept for good, also when signed out.
    host_id: Option<String>,
    account: Option<Account>,
}

impl Saved {
    /// The access token, unless it is about to expire.
    fn token(&self) -> Result<Option<String>> {
        let account = self.account.as_ref();
        let tokens = account.and_then(|account| account.tokens.as_ref());
        let tokens = tokens.context(SIGNED_OUT)?;
        Ok((tokens.expires_at > now() + EARLY).then(|| tokens.access.clone()))
    }
}

/// An account ferrite is registered with. Outlives its tokens, so signing in
/// again needs no new registration.
#[derive(Serialize, Deserialize)]
struct Account {
    client_id: String,
    subject: String,
    email: String,
    tokens: Option<Tokens>,
}

#[derive(Serialize, Deserialize)]
struct Tokens {
    access: String,
    refresh: String,
    /// Unix seconds.
    expires_at: u64,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: String,
    expires_in: u64,
    id_token: Option<String>,
    scope: Option<String>,
}

impl TokenResponse {
    fn tokens(self) -> Tokens {
        Tokens {
            access: self.access_token,
            refresh: self.refresh_token,
            expires_at: now() + self.expires_in,
        }
    }
}

pub struct SignedIn {
    pub email: String,
    /// This is ferrite's first sign-in with the account.
    pub first: bool,
}

impl Auth {
    pub fn new(http: reqwest::Client, issuer: String, path: PathBuf) -> Self {
        Self { http, issuer, path }
    }

    /// The signed-in account.
    pub fn email(&self) -> Result<Option<String>> {
        let account = store::read::<Saved>(&self.path)?.account;
        Ok(account.and_then(|account| account.tokens.map(|_| account.email)))
    }

    /// Signs in through the browser, which `open` is given the address for.
    /// `other` registers another account instead of the saved one.
    pub async fn sign_in(&self, other: bool, open: impl FnOnce(&str)) -> Result<SignedIn> {
        let mut saved: Saved = store::read(&self.path)?;
        let host_id = match &saved.host_id {
            Some(id) => id.clone(),
            None => {
                // Must be on disk before OpenAI first hears of it.
                let id = format!("urn:uuid:{}", uuid()?);
                saved.host_id = Some(id.clone());
                store::write(&self.path, &saved)?;
                id
            }
        };
        let known = saved.account.filter(|_| !other);

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let redirect = format!("http://{}{CALLBACK_PATH}", listener.local_addr()?);
        let [state, nonce, verifier] = [secret()?, secret()?, secret()?];
        let challenge = BASE64.encode(digest::digest(&digest::SHA256, verifier.as_bytes()));
        let mut query = vec![
            ("response_type", "code"),
            ("redirect_uri", &redirect),
            ("scope", SCOPES),
            ("resource", RESOURCE),
            ("state", &state),
            ("nonce", &nonce),
            ("code_challenge_method", "S256"),
            ("code_challenge", &challenge),
            ("ext_agent_host_id", &host_id),
        ];
        match &known {
            Some(account) => query.extend([
                ("client_id", account.client_id.as_str()),
                ("login_hint", &account.email),
            ]),
            None => query.extend([
                ("client_id", REGISTRATION_ID),
                ("agent_name_hint", "ferrite"),
            ]),
        }
        let authorize = format!("{}/api/accounts/authorize", self.issuer);
        open(Url::parse_with_params(&authorize, query)?.as_str());

        let (mut browser, callback) = timeout(
            Duration::from_secs(600),
            wait_for_callback(&listener, &state),
        )
        .await
        .context("nobody finished signing in within ten minutes")??;
        let result = async {
            let callback = callback?;
            let client_id = match (&known, callback.client_id) {
                (Some(account), Some(id)) if id != account.client_id => {
                    bail!("OpenAI answered for a different registration")
                }
                (Some(account), _) => account.client_id.clone(),
                (None, Some(id)) if id != REGISTRATION_ID => id,
                (None, _) => bail!("OpenAI did not finish registering ferrite"),
            };
            let response: TokenResponse = self
                .token_request(&[
                    ("grant_type", "authorization_code"),
                    ("client_id", &client_id),
                    ("code", &callback.code),
                    ("code_verifier", &verifier),
                    ("redirect_uri", &redirect),
                    ("resource", RESOURCE),
                ])
                .await?;
            let id_token = response.id_token.as_deref();
            let id_token = id_token.context("OpenAI sent no identity")?;
            let claims = self.verify(id_token, &client_id, &nonce).await?;
            if let Some(account) = &known {
                ensure!(
                    claims.sub == account.subject,
                    "that is a different account; use /login new to switch"
                );
            }
            let granted = response.scope.as_deref().unwrap_or_default();
            ensure!(
                granted.split(' ').any(|scope| scope == PLAN_SCOPE),
                "ferrite was not allowed to use your ChatGPT plan"
            );
            Ok((client_id, claims, response))
        }
        .await;
        // The browser shows the outcome; a closed tab is no problem.
        let _ = answer(&mut browser, result.is_ok()).await;
        let (client_id, claims, response) = result?;

        let email = claims.email.unwrap_or_else(|| "ChatGPT".to_owned());
        let _lock = self.lock().await?;
        store::write(
            &self.path,
            &Saved {
                host_id: Some(host_id),
                account: Some(Account {
                    client_id,
                    subject: claims.sub,
                    email: email.clone(),
                    tokens: Some(response.tokens()),
                }),
            },
        )?;
        Ok(SignedIn {
            email,
            first: known.is_none(),
        })
    }

    /// A valid access token, renewed first if it is about to expire.
    pub async fn token(&self) -> Result<String> {
        if let Some(token) = store::read::<Saved>(&self.path)?.token()? {
            return Ok(token);
        }
        // Stopping a reply drops this future. The refresh must still finish: it
        // uses up the old refresh token, so its answer has to be saved.
        let auth = self.clone();
        tokio::spawn(async move { auth.refresh().await }).await?
    }

    async fn refresh(&self) -> Result<String> {
        // A refresh token works once, so only one process may use it. Another
        // may have done so while this one waited.
        let _lock = self.lock().await?;
        let mut saved: Saved = store::read(&self.path)?;
        if let Some(token) = saved.token()? {
            return Ok(token);
        }
        let account = saved.account.as_mut().context(SIGNED_OUT)?;
        let tokens = account.tokens.as_ref().context(SIGNED_OUT)?;
        let result: Result<TokenResponse> = self
            .token_request(&[
                ("grant_type", "refresh_token"),
                ("client_id", &account.client_id),
                ("refresh_token", &tokens.refresh),
                ("resource", RESOURCE),
            ])
            .await;
        let response = match result {
            Ok(response) => response,
            Err(error) if error.is::<SessionEnded>() => {
                account.tokens = None;
                store::write(&self.path, &saved)?;
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        let tokens = response.tokens();
        let access = tokens.access.clone();
        account.tokens = Some(tokens);
        store::write(&self.path, &saved)?;
        Ok(access)
    }

    /// Forgets the tokens. Returns whether OpenAI confirmed ending the session.
    pub async fn sign_out(&self) -> Result<bool> {
        let _lock = self.lock().await?;
        let mut saved: Saved = store::read(&self.path)?;
        let account = saved.account.as_mut().context(SIGNED_OUT)?;
        let tokens = account.tokens.take().context(SIGNED_OUT)?;
        let revoke = self
            .http
            .post(format!("{}/api/accounts/oauth/revoke", self.issuer))
            .timeout(Duration::from_secs(10))
            .form(&[
                ("token", tokens.refresh.as_str()),
                ("token_type_hint", "refresh_token"),
                ("client_id", &account.client_id),
            ]);
        let revoked = revoke.send().await;
        store::write(&self.path, &saved)?;
        Ok(revoked.is_ok_and(|response| response.status().is_success()))
    }

    async fn lock(&self) -> Result<std::fs::File> {
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || store::lock(&path)).await?
    }

    async fn token_request(&self, form: &[(&str, &str)]) -> Result<TokenResponse> {
        let request = self
            .http
            .post(format!("{}/api/accounts/oauth/token", self.issuer))
            .timeout(Duration::from_secs(30))
            .form(form);
        let response = request.send().await.context("cannot reach OpenAI")?;
        let status = response.status();
        let body = response.bytes().await?;
        if status.is_success() {
            // The body holds tokens, so it must not end up in an error.
            return serde_json::from_slice(&body)
                .ok()
                .context("unexpected answer from OpenAI");
        }
        let body: Value = serde_json::from_slice(&body).unwrap_or_default();
        let error = &body["error"];
        let code = error
            .as_str()
            .or(error["code"].as_str())
            .unwrap_or_default();
        if matches!(
            code,
            "invalid_grant"
                | "invalid_refresh_token"
                | "token_expired"
                | "refresh_token_expired"
                | "refresh_token_invalidated"
                | "refresh_token_reused"
        ) {
            return Err(SessionEnded.into());
        }
        let detail = body["error_description"]
            .as_str()
            .or(error["message"].as_str());
        bail!(
            "OpenAI refused: {status} {code} {}",
            detail.unwrap_or_default()
        );
    }

    /// Checks that OpenAI issued `token` to `client_id` for this attempt.
    async fn verify(&self, token: &str, client_id: &str, nonce: &str) -> Result<Claims> {
        #[derive(Deserialize)]
        struct Keys {
            keys: Vec<Key>,
        }
        #[derive(Deserialize)]
        struct Key {
            kid: String,
            #[serde(default)]
            n: String,
            #[serde(default)]
            e: String,
        }
        #[derive(Deserialize)]
        struct Header {
            alg: String,
            kid: String,
        }
        let (signed, signature) = token.rsplit_once('.').context("malformed identity")?;
        let (header, claims) = signed.split_once('.').context("malformed identity")?;
        let header: Header = decode(header)?;
        ensure!(header.alg == "RS256", "unexpected identity signature");
        let url = format!("{}/.well-known/jwks.json", self.issuer);
        let keys: Keys = self.http.get(url).send().await?.json().await?;
        let key = keys.keys.iter().find(|key| key.kid == header.kid);
        let key = key.context("identity signed with an unknown key")?;
        RsaPublicKeyComponents {
            n: BASE64.decode(&key.n)?,
            e: BASE64.decode(&key.e)?,
        }
        .verify(
            &RSA_PKCS1_2048_8192_SHA256,
            signed.as_bytes(),
            &BASE64.decode(signature)?,
        )
        .ok()
        .context("the identity's signature is wrong")?;

        let claims: Claims = decode(claims)?;
        let for_us = match &claims.aud {
            Value::String(aud) => aud == client_id,
            Value::Array(auds) => auds.iter().any(|aud| aud == client_id),
            _ => false,
        };
        ensure!(
            claims.iss == self.issuer
                && for_us
                && claims.exp > now()
                && claims.nonce.as_deref() == Some(nonce),
            "the identity is not for this sign-in"
        );
        Ok(claims)
    }
}

/// The saved sign-in no longer works.
#[derive(Debug)]
struct SessionEnded;

impl std::fmt::Display for SessionEnded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("your ChatGPT sign-in has ended; use /login to sign in again")
    }
}

impl std::error::Error for SessionEnded {}

#[derive(Deserialize)]
struct Claims {
    iss: String,
    aud: Value,
    exp: u64,
    nonce: Option<String>,
    sub: String,
    email: Option<String>,
}

fn decode<T: DeserializeOwned>(part: &str) -> Result<T> {
    let bytes = BASE64.decode(part)?;
    serde_json::from_slice(&bytes)
        .ok()
        .context("malformed identity")
}

struct Callback {
    code: String,
    client_id: Option<String>,
}

/// Serves the redirect address until the browser arrives with an answer to
/// this attempt. Browsers also open idle connections and ask for icons.
async fn wait_for_callback(
    listener: &TcpListener,
    state: &str,
) -> Result<(TcpStream, Result<Callback>)> {
    loop {
        let (mut socket, _) = listener.accept().await?;
        let target = timeout(Duration::from_secs(2), read_target(&mut socket)).await;
        let Ok(Ok(target)) = target else { continue };
        let Ok(url) = Url::parse(&format!("http://127.0.0.1{target}")) else {
            continue;
        };
        let value = |name| {
            let mut pairs = url.query_pairs();
            pairs.find_map(|(key, value)| (key == name).then(|| value.into_owned()))
        };
        if url.path() != CALLBACK_PATH || value("state").as_deref() != Some(state) {
            let _ = socket
                .write_all(
                    b"HTTP/1.1 404 Not Found\r\nconnection: close\r\ncontent-length: 0\r\n\r\n",
                )
                .await;
            continue;
        }
        let callback = match (value("error"), value("code")) {
            (Some(error), _) if error == "access_denied" => {
                Err(anyhow::anyhow!("sign-in was declined"))
            }
            (Some(error), _) => Err(anyhow::anyhow!("OpenAI could not sign you in: {error}")),
            (None, Some(code)) => Ok(Callback {
                code,
                client_id: value("client_id"),
            }),
            (None, None) => Err(anyhow::anyhow!("OpenAI sent no sign-in code")),
        };
        return Ok((socket, callback));
    }
}

/// The path and query of an HTTP request.
async fn read_target(socket: &mut TcpStream) -> Result<String> {
    let mut request = Vec::new();
    while !request.windows(4).any(|end| end == b"\r\n\r\n") {
        ensure!(request.len() < 64 * 1024, "request too long");
        ensure!(socket.read_buf(&mut request).await? > 0, "closed early");
    }
    let request = String::from_utf8_lossy(&request);
    let mut words = request.split(' ');
    ensure!(words.next() == Some("GET"), "not a page visit");
    Ok(words.next().context("no address")?.to_owned())
}

async fn answer(socket: &mut TcpStream, ok: bool) -> Result<()> {
    let text = if ok {
        "You're signed in to ferrite. You can close this tab."
    } else {
        "Sign-in did not work. Ferrite shows why."
    };
    let page = format!(
        "<!doctype html><meta charset=utf-8><title>ferrite</title>\
         <body style=\"font:16px system-ui;margin:20vh auto;text-align:center\">{text}"
    );
    let response = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/html\r\ncontent-length: {}\r\n\
         cache-control: no-store\r\nconnection: close\r\n\r\n{page}",
        page.len()
    );
    socket.write_all(response.as_bytes()).await?;
    Ok(socket.shutdown().await?)
}

fn random<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    rand::fill(&mut bytes)
        .ok()
        .context("no randomness available")?;
    Ok(bytes)
}

fn secret() -> Result<String> {
    Ok(BASE64.encode(random::<32>()?))
}

/// A random (version 4) UUID.
fn uuid() -> Result<String> {
    let mut bytes = random::<16>()?;
    bytes[6] = bytes[6] & 0x0f | 0x40;
    bytes[8] = bytes[8] & 0x3f | 0x80;
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    Ok(format!(
        "{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    ))
}

fn now() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |since| since.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_lc_rs::rsa::{KeyPair, KeySize, PublicKeyComponents};
    use aws_lc_rs::signature::{KeyPair as _, RSA_PKCS1_SHA256};
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    /// A stand-in for OpenAI, and the browser in front of it.
    struct OpenAi {
        key: KeyPair,
        issuer: String,
        /// What the browser was last sent to sign in with.
        asked: Mutex<HashMap<String, String>>,
        /// Overrides fields of the identity.
        claims: Mutex<Value>,
        /// Answers refreshes with this error.
        refusal: Mutex<Option<&'static str>>,
        refreshes: Mutex<Vec<String>>,
        scope: Mutex<&'static str>,
    }

    impl OpenAi {
        async fn start() -> (Arc<Self>, Auth) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let openai = Arc::new(Self {
                key: KeyPair::generate(KeySize::Rsa2048).unwrap(),
                issuer: format!("http://{}", listener.local_addr().unwrap()),
                asked: Mutex::default(),
                claims: Mutex::new(json!({})),
                refusal: Mutex::default(),
                refreshes: Mutex::default(),
                scope: Mutex::new(SCOPES),
            });
            let dir = std::env::temp_dir().join(format!("ferrite-{}", uuid().unwrap()));
            let http = reqwest::Client::new();
            let auth = Auth::new(http, openai.issuer.clone(), dir.join("chatgpt.json"));
            let server = openai.clone();
            tokio::spawn(async move {
                loop {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    // Requests here arrive whole or in two quick pieces.
                    while let Ok(Ok(1..)) =
                        timeout(Duration::from_millis(50), socket.read_buf(&mut request)).await
                    {
                    }
                    let request = String::from_utf8(request).unwrap();
                    let (status, body) = server.reply(&request);
                    let reply = format!(
                        "HTTP/1.1 {status} X\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}",
                        body.to_string().len()
                    );
                    socket.write_all(reply.as_bytes()).await.unwrap();
                }
            });
            (openai, auth)
        }

        fn reply(&self, request: &str) -> (u16, Value) {
            if request.starts_with("GET /.well-known/jwks.json") {
                let public: PublicKeyComponents<Vec<u8>> = self.key.public_key().into();
                let part = |bytes: &[u8]| BASE64.encode(bytes);
                return (
                    200,
                    json!({"keys": [{"kid": "k", "n": part(&public.n), "e": part(&public.e)}]}),
                );
            }
            let (_, body) = request.split_once("\r\n\r\n").unwrap();
            let form = Url::parse(&format!("http://x/?{body}")).unwrap();
            let form: HashMap<_, _> = form.query_pairs().into_owned().collect();
            if request.starts_with("POST /api/accounts/oauth/revoke") {
                return (200, json!({}));
            }
            assert_eq!(form["client_id"], "oaiapp_1");
            assert_eq!(form["resource"], RESOURCE);
            let mut answer = json!({
                "access_token": "access", "refresh_token": "refresh-1", "expires_in": 3600,
            });
            if form["grant_type"] == "refresh_token" {
                if let Some(code) = *self.refusal.lock().unwrap() {
                    return (400, json!({"error": {"code": code, "message": "no"}}));
                }
                let mut refreshes = self.refreshes.lock().unwrap();
                refreshes.push(form["refresh_token"].clone());
                answer["access_token"] = "renewed".into();
                answer["refresh_token"] = "refresh-2".into();
                return (200, answer);
            }
            let asked = self.asked.lock().unwrap();
            let challenge = digest::digest(&digest::SHA256, form["code_verifier"].as_bytes());
            assert_eq!(asked["code_challenge"], BASE64.encode(challenge));
            assert_eq!(asked["redirect_uri"], form["redirect_uri"]);
            let mut claims = json!({
                "iss": self.issuer, "aud": ["oaiapp_1"], "exp": now() + 60,
                "nonce": asked["nonce"], "sub": "user", "email": "me@example.com",
            });
            for (name, value) in self.claims.lock().unwrap().as_object().unwrap() {
                claims[name] = value.clone();
            }
            answer["id_token"] = self.sign(&claims).into();
            answer["scope"] = (*self.scope.lock().unwrap()).into();
            (200, answer)
        }

        fn sign(&self, claims: &Value) -> String {
            let part = |value: &Value| BASE64.encode(value.to_string());
            let header = part(&json!({"alg": "RS256", "kid": "k"}));
            let signed = format!("{header}.{}", part(claims));
            let mut signature = vec![0; self.key.public_modulus_len()];
            let random = rand::SystemRandom::new();
            self.key
                .sign(
                    &RSA_PKCS1_SHA256,
                    &random,
                    signed.as_bytes(),
                    &mut signature,
                )
                .unwrap();
            format!("{signed}.{}", BASE64.encode(signature))
        }

        /// Signs in, with `answer` as the query the browser returns with.
        async fn sign_in(&self, auth: &Auth, other: bool, answer: &str) -> Result<SignedIn> {
            let answer = answer.to_owned();
            auth.sign_in(other, |url| {
                let url = Url::parse(url).unwrap();
                let asked: HashMap<_, _> = url.query_pairs().into_owned().collect();
                let back = format!(
                    "{}?state={}&{answer}",
                    asked["redirect_uri"], asked["state"]
                );
                let origin = asked["redirect_uri"].replace(CALLBACK_PATH, "");
                *self.asked.lock().unwrap() = asked;
                tokio::spawn(async move {
                    // Neither of these may count as the answer.
                    let forged = format!("{origin}{CALLBACK_PATH}?state=forged&code=c");
                    for stray in [format!("{origin}/favicon.ico"), forged] {
                        let status = reqwest::get(stray).await.unwrap().status();
                        assert_eq!(status, 404);
                    }
                    let _ = reqwest::get(back).await;
                });
            })
            .await
        }

        fn asked(&self, name: &str) -> Option<String> {
            self.asked.lock().unwrap().get(name).cloned()
        }
    }

    const APPROVED: &str = "code=c&client_id=oaiapp_1";

    fn expire(auth: &Auth) {
        let mut saved: Saved = store::read(&auth.path).unwrap();
        let account = saved.account.as_mut().unwrap();
        account.tokens.as_mut().unwrap().expires_at = now() + EARLY;
        store::write(&auth.path, &saved).unwrap();
    }

    #[tokio::test]
    async fn signs_in_refreshes_once_and_signs_out() {
        use std::os::unix::fs::PermissionsExt;
        let (openai, auth) = OpenAi::start().await;
        let signed_in = openai.sign_in(&auth, false, APPROVED).await.unwrap();
        assert!(signed_in.first);
        assert_eq!(auth.email().unwrap().unwrap(), "me@example.com");
        assert_eq!(auth.token().await.unwrap(), "access");
        assert_eq!(openai.asked("client_id").unwrap(), REGISTRATION_ID);
        let host = openai.asked("ext_agent_host_id");
        let mode = |path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(auth.path.as_path()), 0o600);
        assert_eq!(mode(auth.path.parent().unwrap()), 0o700);

        // Two requests at once must not both spend the refresh token, and one
        // that is stopped midway must not lose the new one.
        expire(&auth);
        let stopped = timeout(Duration::from_millis(10), auth.token()).await;
        assert!(stopped.is_err());
        let (one, two) = tokio::join!(auth.token(), auth.token());
        assert_eq!(
            (one.unwrap(), two.unwrap()),
            ("renewed".into(), "renewed".into())
        );
        assert_eq!(*openai.refreshes.lock().unwrap(), ["refresh-1"]);

        assert!(auth.sign_out().await.unwrap());
        assert_eq!(auth.email().unwrap(), None);
        assert!(
            auth.token()
                .await
                .unwrap_err()
                .to_string()
                .contains("/login")
        );

        // Signing in again reuses the registration.
        let again = openai.sign_in(&auth, false, "code=c").await.unwrap();
        assert!(!again.first);
        assert_eq!(openai.asked("client_id").unwrap(), "oaiapp_1");
        assert_eq!(openai.asked("ext_agent_host_id"), host);
        std::fs::remove_dir_all(auth.path.parent().unwrap()).unwrap();
    }

    #[tokio::test]
    async fn only_a_refused_refresh_ends_the_session() {
        let (openai, auth) = OpenAi::start().await;
        openai.sign_in(&auth, false, APPROVED).await.unwrap();
        expire(&auth);
        *openai.refusal.lock().unwrap() = Some("temporarily_unavailable");
        assert!(auth.token().await.is_err());
        assert!(auth.email().unwrap().is_some());
        *openai.refusal.lock().unwrap() = Some("refresh_token_reused");
        let error = auth.token().await.unwrap_err();
        assert!(error.to_string().contains("/login"));
        assert_eq!(auth.email().unwrap(), None);
        std::fs::remove_dir_all(auth.path.parent().unwrap()).unwrap();
    }

    #[tokio::test]
    async fn rejects_bad_answers() {
        let (openai, auth) = OpenAi::start().await;
        for (answer, claims, error) in [
            ("error=access_denied", json!({}), "declined"),
            ("code=c", json!({}), "registering"),
            (APPROVED, json!({"nonce": "old"}), "not for this sign-in"),
            (APPROVED, json!({"aud": "other"}), "not for this sign-in"),
            (APPROVED, json!({"iss": "other"}), "not for this sign-in"),
            (APPROVED, json!({"exp": 1}), "not for this sign-in"),
        ] {
            *openai.claims.lock().unwrap() = claims;
            let result = openai.sign_in(&auth, false, answer).await;
            let text = result.err().unwrap().to_string();
            assert!(text.contains(error), "{answer}: {text}");
        }
        *openai.claims.lock().unwrap() = json!({});

        *openai.scope.lock().unwrap() = "openid email";
        let result = openai.sign_in(&auth, false, APPROVED).await;
        assert!(result.err().unwrap().to_string().contains("not allowed"));
        *openai.scope.lock().unwrap() = SCOPES;
        assert_eq!(auth.email().unwrap(), None);

        let claims =
            json!({"iss": openai.issuer, "aud": "a", "exp": now() + 60, "nonce": "n", "sub": "s"});
        let good = openai.sign(&claims);
        assert!(auth.verify(&good, "a", "n").await.is_ok());
        let (_, signature) = good.rsplit_once('.').unwrap();
        let mut forged = claims;
        forged["sub"] = "someone else".into();
        let forged = openai.sign(&forged);
        let (signed, _) = forged.rsplit_once('.').unwrap();
        let result = auth
            .verify(&format!("{signed}.{signature}"), "a", "n")
            .await;
        assert!(result.err().unwrap().to_string().contains("signature"));

        // A second account must not slip in as the first.
        openai.sign_in(&auth, false, APPROVED).await.unwrap();
        *openai.claims.lock().unwrap() = json!({"sub": "other"});
        let result = openai.sign_in(&auth, false, APPROVED).await;
        assert!(result.err().unwrap().to_string().contains("/login new"));
        assert!(openai.sign_in(&auth, true, APPROVED).await.is_ok());
        std::fs::remove_dir_all(auth.path.parent().unwrap()).unwrap();
    }
}
