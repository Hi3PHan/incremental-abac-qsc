import learningdatagenerator.LearningDataGenerator;
/** Invoke the author's generator without platform-specific path concatenation. */
public class ResearchLearningBridge {
  public static void main(String[] args) {
    LearningDataGenerator.generateReBACData(args[0],args[1],args[2],args[3]);
  }
}
