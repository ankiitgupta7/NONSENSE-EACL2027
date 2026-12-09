# NONSENSE — project website

Static website for **NONSENSE: Non-Semantic Strings Expose Semanticity Gaps in Dense Retrieval**.

Intended address: https://nonsense-eacl2027.github.io/

## Preview

From this directory:

```bash
python -m http.server 8000 --bind 127.0.0.1
```

Open http://localhost:8000. For a remote machine, forward port 8000 through your editor or SSH. No build or package installation is needed.

## Publish

The website source lives here in the public research repository:
https://github.com/ankiitgupta7/NONSENSE-EACL2027/tree/main/website

The organization repository `nonsense-eacl2027/nonsense-eacl2027.github.io` hosts the site using GitHub Actions. It needs only the deployment workflow, not a second copy of the website.

The organization repository uses `deploy-pages.yml` as `.github/workflows/pages.yml`, with **Settings → Pages → Source → GitHub Actions**. That workflow reads this repository's `main` branch and publishes only the HTML, CSS, JavaScript, assets, license, and `.nojekyll`.

### One-time automatic deployment setup

The source workflow `.github/workflows/deploy-website.yml` requests an organization deployment whenever `website/` changes on `main`. GitHub's default workflow token cannot trigger a workflow in another repository, so configure a dedicated token once:

1. [Create a fine-grained personal access token](https://github.com/settings/personal-access-tokens/new), named `NONSENSE website deployment`.
2. Set **Resource owner** to `nonsense-eacl2027`. Under **Repository access**, select only `nonsense-eacl2027.github.io`.
3. Under **Repository permissions**, grant **Actions: Read and write**. Other optional permissions are unnecessary. Choose an expiration allowed by the organization and renew the secret when the token expires. If GitHub requires organization approval, approve the token before testing.
4. In the **code repository**, [add an Actions repository secret](https://github.com/ankiitgupta7/NONSENSE-EACL2027/settings/secrets/actions/new) named **`NONSENSE_FOR_EACL_2027`**, with the token as its value. Keep the token in GitHub Secrets, never in a file or commit.
5. Push `.github/workflows/deploy-website.yml` and these documentation changes to `main`. That push triggers the first automatic deployment. If already pushed before the secret was configured, rerun **Update public website** once in the code repository's Actions tab.

After this setup, commit and push edits to `website/` as usual. No manual deployment is needed. Code-only changes do not trigger a website deployment.

The source workflow confirms that deployment was requested; the organization's **Publish NONSENSE website** workflow reports whether publication succeeded. The existing **Run workflow** button remains available for recovery. Local preview does not publish anything.

GitHub documents the required Actions write permission in its [workflow dispatch API](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event).

Research code: https://github.com/ankiitgupta7/NONSENSE-EACL2027

## Content

- `index.html`: paper presentation and accessible static result table.
- `styles.css`: responsive layout and reduced-motion styles.
- `script.js`: example selection, result metrics, budget chart, and copy controls.
- `assets/results.csv`: the selected six-dataset view, transcribed from the paper; the mean score gap is calculated from rounded reported scores.
- `assets/mascot.png`: supplied caricature showing the measured Qwen3-Embedding-0.6B ranking for “Is Milk Good for Our Bones?”, placed on the right of the opening text.
- `assets/fonts/`: self-hosted EB Garamond and Spectral, with their SIL Open Font License notices. Prose uses Garamond; titles and accents use Spectral; strings and code use monospace.

The examples are excerpts from the paper, not a live optimization demo. Results are reported measurements; chart lines connect recorded budget checkpoints.

Website code is MIT licensed. Bundled fonts retain their SIL Open Font Licenses. Paper material is from [the author's paper](https://arxiv.org/abs/2611.22353), distributed under CC BY 4.0. Third-party passage excerpts retain their original attribution through the paper and datasets.

The website table shows selected datasets. Headline counts and budget aggregates retain the paper’s full-study scope; the paper contains the complete evaluation.
