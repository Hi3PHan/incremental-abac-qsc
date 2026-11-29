import edu.dar.algo.ABACMiner;
import edu.dar.util.Parser;
import edu.dar.util.Rule;
import edu.dar.util.Triple;
import java.io.*;
import java.util.*;

/** Adapter around the unmodified author code. Algorithm code remains in vendor/. */
public class ResearchAbacBridge {
  public static void main(String[] args) throws Exception {
    long start=System.nanoTime();
    Parser.parseInputFile(args[1]);
    double prep=(System.nanoTime()-start)/1e9;
    double mining=0;
    double wsc=0;
    Collection<Triple<String,String,String>> permissions = Parser.config.getCoveredUP();
    if (args[0].equals("mine")) {
      Parser.config.getRuleList().clear();
      start=System.nanoTime();
      ABACMiner.mineABACPolicy(Parser.config, false, 0, false, true, 0, 0.0, true);
      mining=(System.nanoTime()-start)/1e9;
      permissions = new HashSet<>();
      try (PrintWriter rules = new PrintWriter(args[3])) {
        for (Rule rule : ABACMiner.resultRules) {
          rules.println(rule.toString());
          wsc+=rule.getSize();
          permissions.addAll(ABACMiner.computeCoveredUPTriple(rule, Parser.config));
        }
      }
      ResearchFlatExport.write(ABACMiner.resultRules,Parser.config,args[3]+".native.json");
    }
    List<String> rows = new ArrayList<>();
    for (Triple<String,String,String> t : permissions)
      rows.add(t.getFirst()+"\t"+t.getThird()+"\t"+t.getSecond());
    Collections.sort(rows);
    try (PrintWriter out = new PrintWriter(args[2])) {
      for (String row : rows) out.println(row);
    }
    try(PrintWriter out=new PrintWriter(args[2]+".timing.json")) {
      out.println("{\"mining_seconds\":"+mining+",\"author_preparation_seconds\":"+prep+",\"author_wsc\":"+wsc+"}");
    }
  }
}
