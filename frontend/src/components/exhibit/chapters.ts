export interface Chapter {
  id: string;
  section: string;
  title: string;
  italic: string;
  text: string;
  notes: [string, string][];
}
export const chapters: Chapter[] = [
  {
    id:"top", section:"Architecture atlas", title:"Molecular intelligence.", italic:"At atomic precision.",
    text:"Understand how molecules behave, predict absorption and bioavailability, and accelerate computational drug discovery with BioFusion-MoE.",
    notes:[
      ["Predict Intestinal Absorption","Estimate the likelihood of effective uptake across the intestine."],
      ["Predict Oral Bioavailability","Study how much of an oral dose may reach the bloodstream intact."],
      ["Multimodal Molecular Intelligence","Read one structure in four complementary ways."],
      ["Explainable Drug Discovery AI","Investigate which inputs influenced a research prediction."],
    ],
  },
  {
    id:"intelligence",section:"Molecular intelligence",title:"Every molecule",italic:"holds a story.",
    text:"A chemical structure carries clues about how a compound may behave in the body. BioFusion-MoE learns to read those clues together.",
    notes:[["Molecular input","Start in the studio with a SMILES string: a compact text description of connected atoms."],["Multitask model","A shared representation supports several related pharmacokinetic predictions."]],
  },
  {
    id:"technology",section:"The encoders",title:"One molecule.",italic:"Four perspectives.",
    text:"Different representations make different properties visible. Select an encoder to inspect its input.",
    notes:[["Sequence Transformer","Reads the order and context of tokens in a SMILES sequence."],["Graph Transformer","Follows the bonds between atoms and the neighborhoods they form."],["3D Conformer Encoder","Compares plausible spatial arrangements and interatomic distances."],["Physicochemical Encoder","Reads descriptors and fingerprints, including size, polarity and lipophilicity."]],
  },
  {
    id:"fusion",section:"Cross-attention fusion",title:"Different perspectives.",italic:"Unified intelligence.",
    text:"Cross-attention brings sequence, connectivity, geometry and measured or computed properties into a shared representation. A missing modality can be masked.",
    notes:[["Projected features","Each encoder’s output is mapped into a common feature space."],["Adaptive fusion","Attention combines available inputs in a way that depends on the compound."]],
  },
  {
    id:"experts",section:"Biological mixture of experts",title:"Specialized intelligence",italic:"for complex biology.",
    text:"Six expert networks contribute to a prediction through adaptive routing. Select a node to explore its role. The pulses illustrate the architecture, not live routing weights.",
    notes:[["Solubility","How readily can the compound dissolve?"],["Permeability","How readily can it cross a biological membrane?"],["Transporter","Could transport proteins influence uptake or efflux?"],["Metabolism","How might chemical transformation affect exposure?"],["Intestinal Absorption","What do the combined signals suggest about uptake from the gut?"],["Bioavailability","How much intact compound may reach systemic circulation?"]],
  },
  {
    id:"absorption",section:"Intestinal absorption",title:"Understand how",italic:"molecules are absorbed.",
    text:"An oral compound must cross the intestinal lining before it can reach the circulation. The HIA classifier estimates the probability of effective absorption, not a measured fraction of a dose.",
    notes:[["Lipid bilayer","A conceptual cross-section of a membrane; the paths are not a physical simulation."],["Membrane proteins","Transporters can move a compound into or out of cells."]],
  },
  {
    id:"bioavailability",section:"Oral bioavailability",title:"Beyond absorption.",italic:"Understand bioavailability.",
    text:"F = Fa × Fg × Fh. Absorption is only the beginning: intestinal and hepatic metabolism can reduce the amount reaching systemic circulation. These model factors are latent estimates unless directly supervised.",
    notes:[["Fa · Fraction absorbed","The fraction of an oral dose absorbed from the gut."],["Fg · Intestinal escape","The fraction of absorbed material escaping intestinal metabolism."],["Fh · Hepatic escape","The fraction escaping first-pass metabolism in the liver."]],
  },
  {
    id:"trust",section:"Reliability & explanation",title:"Intelligence you",italic:"can investigate.",
    text:"A result is useful only when its limits are visible. The studio pairs predictions with uncertainty, training-set context and explanations.",
    notes:[["Prediction uncertainty","Intervals and prediction sets communicate uncertainty."],["Applicability domain","Similarity to training chemistry helps flag unfamiliar structures."],["Explainability","Feature attributions describe associations, not proven mechanisms."],["Reliability & abstention","Out-of-domain predictions may be withheld."]],
  },
  {
    id:"research",section:"Research capabilities",title:"Explore possibilities",italic:"beyond prediction.",
    text:"Compare candidate structures across objectives and prioritize experiments through active learning.",
    notes:[["Candidate exploration","Computational alternatives require experimental validation."],["Active learning","Prioritize compounds whose measurements could be informative."]],
  },
  {
    id:"studio",section:"Research studio",title:"The next perspective",italic:"in molecular discovery.",
    text:"Advanced molecular intelligence, designed to make computational research more accessible.",
    notes:[["BioFusion-MoE","Four molecular encoders, adaptive cross-attention and six biological experts."]],
  },
];
