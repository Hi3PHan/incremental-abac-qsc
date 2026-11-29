package util;

/** Versioned entry point for copies of the authors' case-study generator. */
public class PopulationGeneratorV1 {
  static double density = 1.0, odds = 1.0;

  public static BooleanDistrib bool(double p, java.util.Random seed, boolean relation) {
    double changed = relation ? Math.min(1.0, p * density)
                             : odds * p / (1.0 - p + odds * p);
    BooleanDistrib result = new BooleanDistrib(changed);
    result.setSeed(seed.nextLong());
    return result;
  }

  /** Scale draws, retaining the original generator's cardinality bounds. */
  static class Degree extends UniformDistrib {
    final int low, high;
    final java.util.Random rounding;
    Degree(int low, int high, long seed) {
      super(low, high, seed); this.low=low; this.high=high;
      rounding=new java.util.Random(seed ^ 0x61c8864680b583ebL);
    }
    @Override public int getNextDistVal() {
      double target=super.getNextDistVal()*density;
      int result=(int)Math.floor(target);
      if (rounding.nextDouble() < target-result) result++;
      return Math.max(low, Math.min(high, result));
    }
  }

  public static void main(String[] args) {
    if (args.length != 6) throw new IllegalArgumentException("family N seed density odds folder");
    density=Double.parseDouble(args[3]); odds=Double.parseDouble(args[4]);
    CaseStudyGenerator generator;
    if (args[0].equals("eWorkforce")) generator=new EWorkforceCaseStudyGenerator();
    else if (args[0].equals("e-doc")) generator=new EDocumentCaseStudyGenerator();
    else throw new IllegalArgumentException("unknown family");
    Object[] result=generator.generateCaseStudy(args[5]+java.io.File.separator,
                                               "original", Integer.parseInt(args[1]), args[2]);
    if (result == null) throw new IllegalStateException("generator returned null");
  }
}
