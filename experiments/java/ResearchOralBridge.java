import learningdatagenerator.*;
import java.io.*;
import java.util.*;

/** Independent oracle from the DTRM authors' parser/evaluator, not our miner. */
public class ResearchOralBridge {
  public static void main(String[] args) throws Exception {
    Config config = new Config();
    Parser.parseInputFile(args[0], config);
    // The released parser only prints consistency failures and can return an
    // empty ACL with exit code zero. Fail before accepting that as deny-all.
    if (!Parser.checkConsistency(config))
      throw new IllegalArgumentException("invalid ORAL class/object/rule model");
    List<String> rows = new ArrayList<>();
    for (Triple<String,String,String> t : config.getUPList())
      rows.add(t.getFirst()+"\t"+t.getSecond()+"\t"+t.getThird());
    Collections.sort(rows);
    try (PrintWriter out = new PrintWriter(args[1])) {
      for (String row : rows) out.println(row);
    }
  }
}
