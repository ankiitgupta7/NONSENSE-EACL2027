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

1. Push this `website/` folder and the root `setup.sh` to the research repository.
2. Create the public organization repository and copy `deploy-pages.yml` from this folder to `.github/workflows/pages.yml` there.
3. In that organization's repository, select **Settings → Pages → Source → GitHub Actions**.
4. Under **Actions → Publish NONSENSE website**, select **Run workflow** on `main`.

The workflow reads `website/` from the research repository's `main` branch and publishes only the HTML, CSS, JavaScript, assets, license, and `.nojekyll`. Local tests and deployment documentation are excluded.

For later edits, commit and push the website changes here, then run the organization workflow again. A source push alone does not trigger a workflow in the other repository. No personal access token is needed to read the public source.

Research code: https://github.com/ankiitgupta7/NONSENSE-EACL2027

## Content

- `index.html`: paper presentation and accessible static result table.
- `styles.css`: responsive layout and reduced-motion styles.
- `script.js`: example selection, result metrics, budget chart, and copy controls.
- `assets/results.csv`: the selected six-dataset view, transcribed from the paper; the mean score gap is calculated from rounded reported scores.
- `assets/mascot.png`: transparent rendering of the supplied caricature, placed on the right of the opening text.
- `assets/fonts/`: self-hosted EB Garamond and Spectral, with their SIL Open Font License notices. Prose uses Garamond; titles and accents use Spectral; strings and code use monospace.

The examples are excerpts from the paper, not a live optimization demo. Results are reported measurements; chart lines connect recorded budget checkpoints.

Website code is MIT licensed. Bundled fonts retain their SIL Open Font Licenses. Paper material is from [the author's paper](https://arxiv.org/abs/2611.22353), distributed under CC BY 4.0. Third-party passage excerpts retain their original attribution through the paper and datasets.

The website table shows selected datasets. Headline counts and budget aggregates retain the paper’s full-study scope; the paper contains the complete evaluation.
