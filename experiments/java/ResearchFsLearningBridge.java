import rebacdatagenerator.ReBACDataGenerator;
/** Original FS-SEA data generator, direct platform-independent entrypoint. */
public class ResearchFsLearningBridge {
  public static void main(String[] args) {
    ReBACDataGenerator.generateReBACData(args[0],args[1],args[2],args[3]);
  }
}
