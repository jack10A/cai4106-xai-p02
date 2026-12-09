
import Link from "next/link";
import LandingPreview from "./LandingPreview";
import "./landing.css";

export default function Home() {
  return <main className="landing">
    <a href="#main-content" className="landing-skip">Skip to content</a>
    <header className="landing-nav landing-container">
      <Link href="/" className="landing-brand" aria-label="Medical Fact Tracer home"><span className="landing-mark">MF</span><span>Medical Fact Tracer<span className="landing-brand-sub">An explainable AI research project</span></span></Link>
      <nav aria-label="Main navigation"><a href="#approach">The approach</a><a href="#research">The research</a><Link href="/lab" className="landing-nav-cta">Open the lab</Link></nav>
    </header>
    <section id="main-content" className="landing-hero landing-container">
      <div className="landing-hero-copy">
        <p className="landing-eyebrow"><span /> LOOK INSIDE THE PREDICTION</p>
        <h1>A model knows<br />the answer.<br /><em>Where does it<br className="landing-desktop-break" /> come from?</em></h1>
        <p className="landing-intro">Follow a medical fact through GPT-2. Disrupt its internal activations, restore them, and see which layers help recover the answer.</p>
        <div className="landing-actions"><Link href="/lab" className="landing-button">Explore the lab</Link><Link href="/lab?view=research" className="landing-text-link">Browse saved research</Link></div>
        <div className="landing-models"><span>GPT-2 Medium <strong>24 layers</strong></span><i aria-hidden="true" /><span>GPT-2 Large <strong>36 layers</strong></span></div>
      </div>
      <LandingPreview />
    </section>
    <section id="approach" className="landing-approach">
      <div className="landing-container">
        <div className="landing-section-heading"><p className="landing-eyebrow">FROM AN ANSWER TO AN EXPERIMENT</p><h2>Ask more than<br />“Did it get it right?”</h2><p>Three ways to investigate what happens inside the model. Start with a study fact or write your own prompt.</p></div>
        <div className="landing-experiments">
          <Link href="/lab?view=trace" className="landing-experiment">
            <div className="landing-mini-trace" aria-hidden="true"><span /><span /><span /><span /><span /><span /></div>
            <h3>Trace a fact</h3><p>Compare Gaussian noise and a subject-swap control. Inspect where restoring residual, MLP or attention activations recovers the target answer.</p><span className="landing-card-link">Open causal tracing</span>
          </Link>
          <Link href="/lab?view=compare" className="landing-experiment">
            <div className="landing-mini-compare" aria-hidden="true"><span /><span /></div>
            <h3>Compare model sizes</h3><p>Run the same prompt on Medium and Large. Align heatmaps by relative layer depth to explore how localization changes with model size.</p><span className="landing-card-link">Compare Medium and Large</span>
          </Link>
          <Link href="/lab?view=edit" className="landing-experiment">
            <div className="landing-mini-edit" aria-hidden="true"><span>blood</span><span>water</span></div>
            <h3>Test an edit</h3><p>Try a temporary ROME-style MLP edit. Measure the replacement answer and an unrelated control, then restore the original weights.</p><span className="landing-card-link">Open the editing experiment</span>
          </Link>
        </div>
      </div>
    </section>
    <section id="research" className="landing-research landing-container">
      <div><p className="landing-eyebrow">THE RESEARCH QUESTION</p><h2>Does finding a fact<br />tell us where to edit it?</h2><p className="landing-research-intro">A strong tracing signal is a clue, not a guarantee of a successful edit. Explore localization, stability and editing outcomes together.</p><Link href="/lab?view=research" className="landing-button">Inspect the evidence</Link></div>
      <div className="landing-research-list">
        <article><span className="landing-research-tag">LOCALIZATION</span><h3>Where can restoration recover an answer?</h3><p>Inspect layer and token effects, corruption methods, and attention versus MLP pathways.</p></article>
        <article><span className="landing-research-tag">ROBUSTNESS</span><h3>Does the pattern survive a different test?</h3><p>Browse saved experiments on noise, interventions, model size and uncertainty.</p></article>
        <article><span className="landing-research-tag">EDITING</span><h3>Does a rewrite generalize without collateral change?</h3><p>Compare target gain, held-out paraphrase gain and locality KL in the saved editing studies.</p></article>
      </div>
    </section>
    <section className="landing-scope landing-container"><div><span className="landing-eyebrow">READ THE RESULTS WITH CONTEXT</span><h2>Evidence you can inspect.<br />Limits you can see.</h2></div><div><p>Live experiments run your prompt through the backend. Saved research displays completed notebook experiments, with their own datasets and settings.</p><p>This is an exploratory study of pretrained language models. A recovered answer does not establish that a component is necessary, and a small editing study does not establish broad generalization. Medical prompts are research examples, not clinical guidance.</p></div></section>
    <footer className="landing-footer landing-container"><Link href="/" className="landing-brand"><span className="landing-mark">MF</span>Medical Fact Tracer</Link><span>Causal tracing · Model comparison · ROME-style editing</span><Link href="/lab">Enter the lab</Link></footer>
  </main>;
}
